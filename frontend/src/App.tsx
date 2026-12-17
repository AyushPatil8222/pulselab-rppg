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
  const [scanMode, setScanMode] = useState<'30s' | 'continuous'>('30s');
  const [estimatorMode, setEstimatorMode] = useState<'classical' | 'neural'>('classical');
  const [neuralStatus, setNeuralStatus] = useState<'idle' | 'loading' | 'ready'>('idle');
  const [scanElapsed, setScanElapsed] = useState(0);
  const [scanSummary, setScanSummary] = useState<{
    bpm: number | null;
    rmssd_ms: number | null;
    sdnn_ms: number | null;
    respiration_rpm: number | null;
    sqi: number;
    samples: number;
  } | null>(null);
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
  const scanStartRef = useRef<number | null>(null);
  const scanSamplesRef = useRef<TelemetryPayload[]>([]);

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
    scanStartRef.current = null;
    setRunning(false);
    setTelemetry(INITIAL_TELEMETRY);
  };

  const finishTimedScan = () => {
    const valid = scanSamplesRef.current.filter(
      (s) => s.buffer_seconds >= 4.0 && s.sqi.label !== 'POOR' && s.bpm !== null,
    );
    const avg = (vals: (number | null)[]) => {
      const nums = vals.filter((v): v is number => v !== null && Number.isFinite(v));
      if (nums.length === 0) return null;
      return Math.round((nums.reduce((a, b) => a + b, 0) / nums.length) * 10) / 10;
    };
    const sqiAvg =
      valid.length > 0
        ? Math.round(valid.reduce((a, s) => a + s.sqi.score, 0) / valid.length)
        : 0;
    setScanSummary({
      bpm: avg(valid.map((s) => s.bpm)),
      rmssd_ms: avg(valid.map((s) => s.rmssd_ms)),
      sdnn_ms: avg(valid.map((s) => s.sdnn_ms)),
      respiration_rpm: avg(valid.map((s) => s.respiration_rpm)),
      sqi: sqiAvg,
      samples: valid.length,
    });
    stopCamera();
  };

  const startCamera = async () => {
    stopCamera();
    setErrorMsg(null);
    setScanSummary(null);
    setScanElapsed(0);
    scanSamplesRef.current = [];
    scanStartRef.current = performance.now();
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
        if (data.neural_ready) setNeuralStatus('ready');
        else if (data.neural_loading) setNeuralStatus('loading');
        scanSamplesRef.current.push(data);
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
        const vw = v.videoWidth || 320;
        const vh = v.videoHeight || 240;
        const scale = Math.min(1, 320 / Math.max(vw, vh));
        const cw = Math.max(160, Math.round(vw * scale));
        const ch = Math.max(120, Math.round(vh * scale));
        if (capCanvas.width !== cw || capCanvas.height !== ch) {
          capCanvas.width = cw;
          capCanvas.height = ch;
        }
        ctx.drawImage(v, 0, 0, cw, ch);
        const image = capCanvas.toDataURL('image/jpeg', 0.92);
        const ts = performance.now() / 1000;
        if (scanStartRef.current !== null) {
          const elapsed = (performance.now() - scanStartRef.current) / 1000;
          setScanElapsed(elapsed);
          if (scanMode === '30s' && elapsed >= 30.0) {
            finishTimedScan();
            return;
          }
        }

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
              scanSamplesRef.current.push(data);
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
    const lineColor = isPoorColor ? 'rgba(245, 158, 11, 0.78)' : 'rgba(125, 211, 252, 0.8)';
    const nodeColor = isPoorColor ? '#fbbf24' : '#bae6fd';

    // Geometric biometric constellation lines
    ctx.save();
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1.3;
    ctx.shadowColor = isPoorColor ? '#f59e0b' : '#38bdf8';
    ctx.shadowBlur = 8;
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
    ctx.strokeStyle = isPoorColor ? '#f59e0b' : '#38bdf8';
    ctx.lineWidth = 2.5;
    ctx.shadowColor = isPoorColor ? '#f59e0b' : '#0ea5e9';
    ctx.shadowBlur = 12;
    ctx.beginPath();
    ctx.moveTo(x0, y0 + b); ctx.lineTo(x0, y0); ctx.lineTo(x0 + b, y0);
    ctx.moveTo(x1 - b, y0); ctx.lineTo(x1, y0); ctx.lineTo(x1, y0 + b);
    ctx.moveTo(x0, y1 - b); ctx.lineTo(x0, y1); ctx.lineTo(x0 + b, y1);
    ctx.moveTo(x1 - b, y1); ctx.lineTo(x1, y1); ctx.lineTo(x1, y1 - b);
    ctx.stroke();

    // Animated biometric scan-line sweep across face box
    const phase = (performance.now() / 1800) % 1;
    const scanY = y0 + phase * (y1 - y0);
    const grad = ctx.createLinearGradient(x0, scanY, x1, scanY);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0)');
    grad.addColorStop(0.5, isPoorColor ? 'rgba(245, 158, 11, 0.8)' : 'rgba(125, 211, 252, 0.95)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0)');
    ctx.strokeStyle = grad;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(x0 + 4, scanY);
    ctx.lineTo(x1 - 4, scanY);
    ctx.stroke();

    // HUD lock label above bounding box
    ctx.shadowBlur = 0;
    ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = isPoorColor ? '#fbbf24' : '#67e8f9';
    ctx.fillText(
      isPoorColor ? 'SIGNAL UNSTABLE • HOLD STILL' : 'BIOMETRIC LOCK • FULL-FACE ROI',
      x0,
      Math.max(14, y0 - 6),
    );
    ctx.restore();
  }, [telemetry]);

  useEffect(() => () => stopCamera(), []);

  const switchEstimator = async (mode: 'classical' | 'neural') => {
    setEstimatorMode(mode);
    if (mode === 'neural' && neuralStatus === 'idle') {
      setNeuralStatus('loading');
    }
    try {
      const res = await fetch('/api/mode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      });
      if (res.ok) {
        const d = await res.json();
        setNeuralStatus(d.neural_ready ? 'ready' : d.neural_loading ? 'loading' : 'idle');
      }
    } catch {
      // ignore
    }
  };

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
  const isPoor = running && !isBuffering && telemetry.sqi.label === 'POOR';
  const sqiStroke = !running
    ? '#38bdf8'
    : isBuffering
      ? '#60a5fa'
      : telemetry.sqi.label === 'GOOD'
        ? '#38bdf8'
        : telemetry.sqi.label === 'FAIR'
          ? '#f59e0b'
          : '#f43f5e';

  return (
    <div className={dark ? 'dark' : ''}>
      <div className="min-h-screen flex flex-col bg-slate-100 dark:bg-[#020b1c] text-slate-900 dark:text-sky-50 selection:bg-sky-500/30">
        <header className="border-b border-sky-400/25 bg-white/80 dark:bg-[#031026]/85 backdrop-blur-md sticky top-0 z-20 shadow-[0_4px_24px_rgba(14,165,233,0.12)]">
          <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-sky-400 via-blue-500 to-cyan-300 flex items-center justify-center text-slate-950 font-black text-sm shadow-[0_0_18px_rgba(56,189,248,0.55)]">
                P
              </div>
              <div>
                <span className="text-lg font-bold tracking-tight bg-gradient-to-r from-sky-300 via-blue-400 to-cyan-300 bg-clip-text text-transparent">
                  PulseLab
                </span>
                <span className="ml-2.5 text-[11px] font-mono px-2 py-0.5 rounded-full border border-sky-400/35 bg-sky-500/10 text-sky-600 dark:text-sky-300">
                  ON-DEVICE • ZERO UPLOAD
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2.5">
              <div className="flex items-center rounded-xl border border-sky-400/35 bg-slate-900/50 dark:bg-[#04142e]/80 p-1 backdrop-blur-md">
                <button
                  onClick={() => setTab('live')}
                  className={`px-3.5 py-1.5 rounded-lg text-xs font-mono uppercase tracking-wider transition ${
                    tab === 'live'
                      ? 'bg-sky-500/25 text-sky-200 border border-sky-400/60 shadow-[0_0_16px_rgba(56,189,248,0.4)]'
                      : 'text-slate-400 hover:text-sky-200 border border-transparent'
                  }`}
                >
                  Live HUD
                </button>
                <button
                  onClick={() => setTab('calibration')}
                  className={`px-3.5 py-1.5 rounded-lg text-xs font-mono uppercase tracking-wider transition ${
                    tab === 'calibration'
                      ? 'bg-sky-500/25 text-sky-200 border border-sky-400/60 shadow-[0_0_16px_rgba(56,189,248,0.4)]'
                      : 'text-slate-400 hover:text-sky-200 border border-transparent'
                  }`}
                >
                  Calibration
                </button>
              </div>
              <button
                onClick={() => setDark((d) => !d)}
                className="px-3 py-2 rounded-xl border border-sky-400/35 bg-slate-900/40 dark:bg-[#04142e]/80 text-xs font-mono uppercase tracking-wider text-sky-300 hover:bg-sky-500/20 hover:border-sky-300/60 transition shadow-[0_0_14px_rgba(56,189,248,0.18)]"
              >
                {dark ? '☀ Light' : '☾ Dark'}
              </button>
            </div>
          </div>
        </header>

        <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-5 space-y-4">
          <div className="rounded-xl border border-sky-400/25 bg-sky-500/10 px-4 py-2 text-xs text-sky-700 dark:text-sky-200/90 flex items-center justify-between">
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

          {tab === 'calibration' && (
            <CalibrationView currentCameraBpm={isPoor || isBuffering ? null : telemetry.bpm} />
          )}
          <div
            className={
              tab === 'live'
                ? 'relative w-full h-[calc(100vh-145px)] min-h-[540px] rounded-2xl overflow-hidden border border-sky-400/35 bg-[#031026] shadow-[0_0_45px_rgba(14,165,233,0.22)]'
                : 'hidden'
            }
          >
              {/* Full-bleed live camera + Face Mesh HUD canvas */}
              <video
                ref={videoRef}
                muted
                playsInline
                className="absolute inset-0 w-full h-full object-cover"
              />
              {!running && scanSummary && (
                <div className="absolute inset-0 z-20 flex items-center justify-center bg-slate-950/85 backdrop-blur-md p-4">
                  <div className="w-full max-w-md rounded-2xl border border-cyan-400/40 bg-slate-900/90 p-6 shadow-[0_0_40px_rgba(34,211,238,0.2)] text-center space-y-4">
                    <div className="text-[11px] font-mono uppercase tracking-[0.25em] text-emerald-400">
                      30s Biometric Scan Complete
                    </div>
                    {scanSummary.bpm !== null ? (
                      <div>
                        <div className="text-5xl font-bold tabular-nums bg-gradient-to-r from-cyan-300 to-emerald-400 bg-clip-text text-transparent">
                          {scanSummary.bpm}
                          <span className="text-base font-normal text-slate-400 ml-1.5">BPM</span>
                        </div>
                        <div className="text-xs font-mono text-slate-400 mt-1">
                          Avg SQI {scanSummary.sqi}% • {scanSummary.samples} valid frames
                        </div>
                      </div>
                    ) : (
                      <div className="text-sm text-rose-400">
                        Not enough GOOD/FAIR frames captured. Try again in brighter front lighting.
                      </div>
                    )}
                    <div className="grid grid-cols-3 gap-2 pt-1">
                      <div className="rounded-xl border border-cyan-500/20 bg-slate-950/70 p-2.5">
                        <div className="text-[10px] text-slate-400">RMSSD</div>
                        <div className="text-sm font-bold text-cyan-300">
                          {scanSummary.rmssd_ms !== null ? `${scanSummary.rmssd_ms} ms` : '--'}
                        </div>
                      </div>
                      <div className="rounded-xl border border-cyan-500/20 bg-slate-950/70 p-2.5">
                        <div className="text-[10px] text-slate-400">SDNN</div>
                        <div className="text-sm font-bold text-cyan-300">
                          {scanSummary.sdnn_ms !== null ? `${scanSummary.sdnn_ms} ms` : '--'}
                        </div>
                      </div>
                      <div className="rounded-xl border border-cyan-500/20 bg-slate-950/70 p-2.5">
                        <div className="text-[10px] text-slate-400">Resp</div>
                        <div className="text-sm font-bold text-emerald-400">
                          {scanSummary.respiration_rpm !== null
                            ? `${scanSummary.respiration_rpm} rpm`
                            : '--'}
                        </div>
                      </div>
                    </div>
                    <div className="flex justify-center gap-3 pt-2">
                      <button
                        onClick={startCamera}
                        className="rounded-xl border border-cyan-300/60 bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 px-5 py-2 text-xs font-mono uppercase tracking-wider"
                      >
                        ▶ Scan Again
                      </button>
                      <button
                        onClick={() => setScanSummary(null)}
                        className="rounded-xl border border-slate-700 px-4 py-2 text-xs font-mono uppercase tracking-wider text-slate-300 hover:bg-slate-800"
                      >
                        Dismiss
                      </button>
                    </div>
                  </div>
                </div>
              )}
              {!running && !scanSummary && (
                <div
                  className="absolute inset-0 flex flex-col items-center justify-center"
                  style={{
                    backgroundImage:
                      'radial-gradient(circle at center, rgba(14,165,233,0.26) 0%, rgba(2,11,28,0.96) 70%), linear-gradient(rgba(56,189,248,0.08) 1px, transparent 1px), linear-gradient(90deg, rgba(56,189,248,0.08) 1px, transparent 1px)',
                    backgroundSize: '100% 100%, 28px 28px, 28px 28px',
                  }}
                >
                  {/* Outer HUD corner frame */}
                  <div className="absolute inset-4 pointer-events-none border border-sky-400/20 rounded-xl" />

                  <button
                    onClick={startCamera}
                    className="group relative w-60 h-60 flex items-center justify-center rounded-full focus:outline-none"
                  >
                    <div
                      className="absolute inset-0 rounded-full border-2 border-sky-400/50 border-dashed animate-spin"
                      style={{ animationDuration: '20s' }}
                    />
                    <div
                      className="absolute inset-3 rounded-full border border-blue-400/50 border-dotted animate-spin"
                      style={{ animationDuration: '12s', animationDirection: 'reverse' }}
                    />
                    <div className="absolute inset-6 rounded-full bg-sky-500/15 border border-sky-300/60 group-hover:bg-sky-500/25 group-hover:scale-105 transition shadow-[0_0_45px_rgba(56,189,248,0.4)]" />
                    <div className="relative text-center px-4">
                      <div className="text-[11px] font-mono tracking-[0.28em] text-sky-300">
                        OPTICAL rPPG
                      </div>
                      <div className="text-sm font-bold text-white mt-1 tracking-wide">
                        INITIATE SCAN
                      </div>
                      <div className="text-[10px] font-mono text-sky-300/90 mt-1">
                        30 Hz • FULL-FACE ROI
                      </div>
                    </div>
                  </button>
                </div>
              )}
              <canvas
                ref={overlayRef}
                className="absolute inset-0 w-full h-full pointer-events-none"
              />

              {/* Top HUD Bar */}
              <div className="absolute top-3 left-3 right-3 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
                <div className="pointer-events-auto flex items-center gap-2 rounded-xl border border-cyan-400/25 bg-slate-950/60 backdrop-blur-md px-3 py-1.5 text-xs text-cyan-200">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      running ? 'bg-emerald-400 animate-pulse' : 'bg-slate-500'
                    }`}
                  />
                  <span className="font-mono tracking-wider">
                    {running
                      ? scanMode === '30s'
                        ? `SCANNING • ${Math.max(0, Math.ceil(30 - scanElapsed))}s LEFT`
                        : `LIVE • BUFFER ${bufSec.toFixed(1)}s`
                      : 'STANDBY'}
                  </span>
                </div>

                <div className="pointer-events-auto flex items-center gap-2">
                  <div className="hidden md:flex items-center rounded-xl border border-cyan-500/30 bg-slate-950/70 p-0.5 backdrop-blur-md">
                    <button
                      onClick={() => switchEstimator('classical')}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-mono uppercase transition ${
                        estimatorMode === 'classical'
                          ? 'bg-emerald-500/25 text-emerald-200'
                          : 'text-slate-400 hover:text-emerald-200'
                      }`}
                    >
                      POS+CHROM
                    </button>
                    <button
                      onClick={() => switchEstimator('neural')}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-mono uppercase transition ${
                        estimatorMode === 'neural'
                          ? 'bg-cyan-500/25 text-cyan-200'
                          : 'text-slate-400 hover:text-cyan-200'
                      }`}
                    >
                      {neuralStatus === 'loading' ? 'FacePhys...' : 'FacePhys AI'}
                    </button>
                  </div>
                  <div className="hidden sm:flex items-center rounded-xl border border-cyan-500/30 bg-slate-950/70 p-0.5 backdrop-blur-md">
                    <button
                      onClick={() => setScanMode('30s')}
                      disabled={running}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-mono uppercase transition disabled:opacity-50 ${
                        scanMode === '30s'
                          ? 'bg-cyan-500/25 text-cyan-200'
                          : 'text-slate-400 hover:text-cyan-200'
                      }`}
                    >
                      30s Scan
                    </button>
                    <button
                      onClick={() => setScanMode('continuous')}
                      disabled={running}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-mono uppercase transition disabled:opacity-50 ${
                        scanMode === 'continuous'
                          ? 'bg-cyan-500/25 text-cyan-200'
                          : 'text-slate-400 hover:text-cyan-200'
                      }`}
                    >
                      Continuous
                    </button>
                  </div>
                  {!running ? (
                    <button
                      onClick={startCamera}
                      className="rounded-xl border border-cyan-300/60 bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 backdrop-blur-md px-4 py-1.5 text-xs font-mono uppercase tracking-wider transition shadow-[0_0_18px_rgba(34,211,238,0.3)]"
                    >
                      ▶ Start Scan
                    </button>
                  ) : (
                    <button
                      onClick={stopCamera}
                      className="rounded-xl border border-rose-400/50 bg-rose-500/15 hover:bg-rose-500/25 text-rose-200 backdrop-blur-md px-4 py-1.5 text-xs font-mono uppercase tracking-wider transition shadow-[0_0_14px_rgba(244,63,94,0.25)]"
                    >
                      ■ Stop Scan
                    </button>
                  )}
                  <button
                    onClick={toggleRecord}
                    disabled={!running}
                    className={`rounded-xl px-3.5 py-1.5 text-xs font-mono uppercase tracking-wider backdrop-blur-md transition disabled:opacity-35 ${
                      recording
                        ? 'border border-rose-400 bg-rose-600/80 text-white animate-pulse shadow-[0_0_18px_rgba(244,63,94,0.45)]'
                        : 'border border-emerald-400/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20'
                    }`}
                  >
                    {recording ? '● Recording' : '● Record'}
                  </button>
                </div>
              </div>

              {/* Top-Left Floating HUD: System Pipeline Status */}
              <div className="hidden lg:flex flex-col gap-2 absolute left-3 top-14 w-64 z-10 pointer-events-none">
                <div className="rounded-xl border border-cyan-400/30 bg-slate-950/60 backdrop-blur-md p-3 shadow-[0_0_20px_rgba(6,182,212,0.12)]">
                  <div className="text-[10px] font-mono uppercase tracking-widest text-cyan-300 mb-2">
                    Pipeline Telemetry
                  </div>
                  <div className="space-y-1.5 text-[11px] font-mono">
                    <div className="flex justify-between">
                      <span className="text-slate-400">FACE LOCK</span>
                      <span className={telemetry.face_detected ? 'text-emerald-400' : 'text-slate-400'}>
                        {running ? (telemetry.face_detected ? 'LOCKED' : 'SEARCHING') : 'IDLE'}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">ESTIMATOR</span>
                      <span className="text-cyan-300">
                        {estimatorMode === 'neural'
                          ? neuralStatus === 'ready'
                            ? 'FacePhys.rlap'
                            : 'FacePhys (JIT...)'
                          : 'POS + CHROM'}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">SKIN MASK</span>
                      <span className="text-emerald-400">YCrCb FILTER</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">PASSBAND</span>
                      <span className="text-cyan-300">0.75–2.5 Hz</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">SAMPLING</span>
                      <span className="text-emerald-400">30.0 Hz</span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Left Floating HUD: BVP Waveform + PSD Spectrum */}
              <div className="hidden md:flex flex-col gap-3 absolute left-3 bottom-3 w-80 z-10 pointer-events-none">
                <div className="rounded-2xl border border-cyan-400/35 bg-slate-950/60 backdrop-blur-md p-3.5 shadow-[0_0_24px_rgba(6,182,212,0.14)]">
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-[10px] font-semibold uppercase tracking-widest text-cyan-300">
                      Pulse Waveform (BVP)
                    </span>
                    <span className="text-[10px] font-mono text-slate-400">
                      {telemetry.waveform.length > 0 ? `${telemetry.waveform.length} pts` : 'WAIT'}
                    </span>
                  </div>
                  <svg viewBox="0 0 300 72" className="w-full h-16 overflow-visible">
                    <line
                      x1={0}
                      y1={36}
                      x2={300}
                      y2={36}
                      stroke="rgba(148,163,184,0.2)"
                      strokeDasharray="3 3"
                    />
                    {telemetry.waveform.length > 1 && (
                      <path
                        d={telemetry.waveform
                          .map((v, i) => {
                            const x = (i / (telemetry.waveform.length - 1)) * 300;
                            const c = Math.max(-3, Math.min(3, v));
                            const y = 66 - ((c + 3) / 6) * 60;
                            return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                          })
                          .join(' ')}
                        fill="none"
                        stroke={isPoor || isBuffering ? '#f59e0b' : '#22d3ee'}
                        strokeWidth={2}
                        style={{
                          filter: `drop-shadow(0 0 5px ${
                            isPoor || isBuffering ? '#f59e0b' : '#22d3ee'
                          })`,
                        }}
                      />
                    )}
                  </svg>
                </div>

                <div className="rounded-2xl border border-cyan-400/25 bg-slate-950/55 backdrop-blur-md p-3.5 shadow-lg">
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-[10px] font-semibold uppercase tracking-widest text-cyan-300">
                      PSD Spectrum
                    </span>
                    <span className="text-[10px] font-mono text-slate-400">0.75–2.5 Hz</span>
                  </div>
                  <div className="h-14 flex items-end gap-1">
                    {(telemetry.spectrum && telemetry.spectrum.length > 0
                      ? telemetry.spectrum
                      : Array.from({ length: 24 }, () => 0.08)
                    ).map((val, idx) => (
                      <div
                        key={idx}
                        className="flex-1 rounded-t transition-all duration-300"
                        style={{
                          height: `${Math.max(8, Math.round(val * 100))}%`,
                          background:
                            val > 0.75
                              ? 'linear-gradient(to top, #06b6d4, #34d399)'
                              : 'rgba(34, 211, 238, 0.38)',
                        }}
                      />
                    ))}
                  </div>
                </div>
              </div>

              {/* Right Floating HUD: BPM + SQI Ring + HRV/Resp */}
              <div className="flex flex-col gap-3 absolute right-3 bottom-3 w-80 max-w-[calc(100%-1.5rem)] z-10 pointer-events-none">
                <div className="rounded-2xl border border-cyan-400/25 bg-slate-950/60 backdrop-blur-md p-4 shadow-lg flex items-center justify-between gap-3">
                  <div className="flex-1 min-w-0">
                    <div className="text-[10px] font-semibold uppercase tracking-widest text-cyan-300 mb-1">
                      Cardiac Telemetry
                    </div>
                    {!running ? (
                      <div className="text-xs text-slate-300">
                        Click <strong>Start Camera</strong> to lock onto face.
                      </div>
                    ) : isBuffering ? (
                      <div>
                        <div className="text-sm font-semibold text-sky-400">Calibrating...</div>
                        <div className="text-[11px] text-slate-300 mt-0.5">
                          {bufSec.toFixed(1)}s / 4.0s
                        </div>
                      </div>
                    ) : isPoor ? (
                      <div className="text-rose-400">
                        <div className="text-xs font-bold">POOR SIGNAL — SUPPRESSED</div>
                        <div className="text-[11px] opacity-85 mt-0.5">
                          Hold still & face front light
                        </div>
                      </div>
                    ) : (
                      <div>
                        <div className="text-4xl font-bold tracking-tight tabular-nums bg-gradient-to-r from-cyan-300 to-emerald-400 bg-clip-text text-transparent">
                          {telemetry.bpm ?? '--'}
                          <span className="text-sm font-normal text-slate-300 ml-1">BPM</span>
                        </div>
                        <div className="text-[10px] text-emerald-400 font-mono mt-0.5">
                          SQI {telemetry.sqi.label} • LOCKED
                        </div>
                      </div>
                    )}
                  </div>

                  <RadialGauge
                    value={
                      !running
                        ? 0
                        : isBuffering
                          ? Math.round((bufSec / 4.0) * 100)
                          : Math.round(telemetry.sqi.score)
                    }
                    label={
                      !running
                        ? '--'
                        : isBuffering
                          ? `${Math.min(100, Math.round((bufSec / 4.0) * 100))}%`
                          : `${Math.round(telemetry.sqi.score)}%`
                    }
                    sublabel={!running ? 'IDLE' : isBuffering ? 'BUF' : telemetry.sqi.label}
                    colorClass={
                      !running
                        ? 'text-cyan-300'
                        : isBuffering
                          ? 'text-sky-400'
                          : isPoor
                            ? 'text-rose-400'
                            : 'text-emerald-400'
                    }
                    strokeColor={sqiStroke}
                  />
                </div>

                <div className="grid grid-cols-3 gap-2">
                  <div className="rounded-xl border border-cyan-400/25 bg-slate-950/60 backdrop-blur-md p-2.5 text-center">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">RMSSD</div>
                    <div className="text-base font-bold tabular-nums text-cyan-300 mt-0.5">
                      {isPoor || isBuffering || telemetry.rmssd_ms === null
                        ? '--'
                        : `${telemetry.rmssd_ms}`}
                      <span className="text-[10px] font-normal text-slate-400 ml-0.5">ms</span>
                    </div>
                  </div>
                  <div className="rounded-xl border border-cyan-400/25 bg-slate-950/60 backdrop-blur-md p-2.5 text-center">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">SDNN</div>
                    <div className="text-base font-bold tabular-nums text-cyan-300 mt-0.5">
                      {isPoor || isBuffering || telemetry.sdnn_ms === null
                        ? '--'
                        : `${telemetry.sdnn_ms}`}
                      <span className="text-[10px] font-normal text-slate-400 ml-0.5">ms</span>
                    </div>
                  </div>
                  <div className="rounded-xl border border-cyan-400/25 bg-slate-950/60 backdrop-blur-md p-2.5 text-center">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">Resp</div>
                    <div className="text-base font-bold tabular-nums text-emerald-400 mt-0.5">
                      {isPoor || isBuffering || telemetry.respiration_rpm === null
                        ? '--'
                        : `${telemetry.respiration_rpm}`}
                      <span className="text-[10px] font-normal text-slate-400 ml-0.5">rpm</span>
                    </div>
                  </div>
                </div>
              </div>

              {savedPath && (
                <div className="absolute bottom-3 left-1/2 -translate-x-1/2 z-10 rounded-lg bg-slate-950/80 border border-emerald-500/40 px-3 py-1 text-xs font-mono text-emerald-400">
                  Saved: {savedPath}
                </div>
              )}
            </div>
        </main>

        <footer className="border-t border-cyan-500/15 py-2.5 text-center text-xs text-slate-500">
          Wellness estimate only, not a medical device.
        </footer>
      </div>
    </div>
  );
}

export default App;
