import React, { useEffect, useRef, useState } from 'react';
import { CalibrationView } from './components/CalibrationView';
import { WaveformChart } from './components/WaveformChart';
import type { TelemetryPayload } from './types';

const INITIAL_TELEMETRY: TelemetryPayload = {
  bpm: null,
  rmssd_ms: null,
  sdnn_ms: null,
  respiration_rpm: null,
  sqi: { score: 0, label: 'POOR', reasons: ['Camera stopped'] },
  waveform: [],
  roi_polygons: [],
  face_detected: false,
  buffer_seconds: 0,
  recording: false,
};

export function App() {
  const [dark, setDark] = useState(true);
  const [tab, setTab] = useState<'live' | 'calibration'>('live');
  const [running, setRunning] = useState(false);
  const [recording, setRecording] = useState(false);
  const [savedPath, setSavedPath] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryPayload>(INITIAL_TELEMETRY);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const meshEdgesRef = useRef<number[][]>([]);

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
    fetch('/api/mesh-topology')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.edges) meshEdgesRef.current = d.edges;
      })
      .catch(() => {});
  }, []);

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
    const isPoorColor = telemetry.sqi.label === 'POOR';

    if (pts.length >= 468) {
      // Sparse geometric biometric mesh (matching reference HUD style)
      const nodes = [
        10, 67, 297, 21, 251, 70, 300, 33, 133, 362, 263,
        168, 4, 98, 327, 234, 454, 61, 291, 17, 152,
      ];
      const edges: [number, number][] = [
        [10, 67], [10, 297], [67, 21], [297, 251], [67, 168], [297, 168], [10, 168],
        [21, 70], [251, 300], [70, 168], [300, 168], [70, 33], [300, 263],
        [33, 133], [133, 168], [168, 362], [362, 263],
        [21, 234], [251, 454], [234, 33], [454, 263],
        [168, 4], [133, 4], [362, 4], [33, 98], [263, 327],
        [234, 98], [454, 327], [98, 4], [327, 4],
        [234, 61], [454, 291], [98, 61], [327, 291], [4, 61], [4, 291],
        [61, 17], [291, 17], [61, 152], [291, 152], [17, 152],
        [234, 152], [454, 152],
      ];

      ctx.save();
      ctx.strokeStyle = isPoorColor ? 'rgba(251, 191, 36, 0.7)' : 'rgba(186, 230, 253, 0.78)';
      ctx.shadowColor = isPoorColor ? '#f59e0b' : '#22d3ee';
      ctx.shadowBlur = 8;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (const [i, j] of edges) {
        const p1 = pts[i];
        const p2 = pts[j];
        if (!p1 || !p2) continue;
        ctx.moveTo(p1[0] * canvas.width, p1[1] * canvas.height);
        ctx.lineTo(p2[0] * canvas.width, p2[1] * canvas.height);
      }
      ctx.stroke();

      // Glowing circular nodes at key facial landmarks
      ctx.fillStyle = isPoorColor ? '#fde68a' : '#a5f3fc';
      for (const idx of nodes) {
        const p = pts[idx];
        if (!p) continue;
        ctx.beginPath();
        ctx.arc(p[0] * canvas.width, p[1] * canvas.height, 3.2, 0, Math.PI * 2);
        ctx.fill();
      }

      // Corner bounding-box brackets around face
      let minX = 1;
      let minY = 1;
      let maxX = 0;
      let maxY = 0;
      for (const [nx, ny] of pts) {
        if (nx < minX) minX = nx;
        if (ny < minY) minY = ny;
        if (nx > maxX) maxX = nx;
        if (ny > maxY) maxY = ny;
      }
      const x0 = minX * canvas.width - 16;
      const y0 = minY * canvas.height - 16;
      const x1 = maxX * canvas.width + 16;
      const y1 = maxY * canvas.height + 16;
      const b = 22;
      ctx.strokeStyle = isPoorColor ? '#f59e0b' : '#22d3ee';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(x0, y0 + b); ctx.lineTo(x0, y0); ctx.lineTo(x0 + b, y0);
      ctx.moveTo(x1 - b, y0); ctx.lineTo(x1, y0); ctx.lineTo(x1, y0 + b);
      ctx.moveTo(x0, y1 - b); ctx.lineTo(x0, y1); ctx.lineTo(x0 + b, y1);
      ctx.moveTo(x1 - b, y1); ctx.lineTo(x1, y1); ctx.lineTo(x1, y1 - b);
      ctx.stroke();
      ctx.restore();
    } else if (telemetry.roi_polygons.length > 0) {
      ctx.strokeStyle = isPoorColor ? '#f59e0b' : '#10b981';
      ctx.fillStyle = isPoorColor ? 'rgba(245, 158, 11, 0.16)' : 'rgba(16, 185, 129, 0.18)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (const poly of telemetry.roi_polygons) {
        if (poly.length < 3) continue;
        poly.forEach(([nx, ny], idx) => {
          const x = nx * canvas.width;
          const y = ny * canvas.height;
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.closePath();
      }
      ctx.fill('evenodd');
      ctx.stroke();
    }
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

  const isBuffering = running && telemetry.buffer_seconds < 4.0;
  const isPoor = !isBuffering && telemetry.sqi.label === 'POOR';
  const badgeClasses = isBuffering
    ? 'bg-sky-500/15 text-sky-400 border-sky-500/30'
    : telemetry.sqi.label === 'GOOD'
      ? 'bg-emerald-500/15 text-emerald-500 border-emerald-500/30'
      : telemetry.sqi.label === 'FAIR'
        ? 'bg-amber-500/15 text-amber-500 border-amber-500/30'
        : 'bg-rose-500/15 text-rose-500 border-rose-500/30';

  return (
    <div className={dark ? 'dark' : ''}>
      <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
        <header className="border-b border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/80 backdrop-blur">
          <div className="max-w-6xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <span className="text-xl font-bold tracking-tight text-emerald-500">PulseLab</span>
              <span className="text-xs px-2 py-0.5 rounded-full bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                100% On-Device • No Upload
              </span>
            </div>

            <div className="flex items-center gap-2">
              <button
                onClick={() => setTab('live')}
                className={`px-3 py-1.5 rounded-lg text-sm font-medium ${
                  tab === 'live'
                    ? 'bg-emerald-600 text-white'
                    : 'hover:bg-slate-200 dark:hover:bg-slate-800'
                }`}
              >
                Live Monitor
              </button>
              <button
                onClick={() => setTab('calibration')}
                className={`px-3 py-1.5 rounded-lg text-sm font-medium ${
                  tab === 'calibration'
                    ? 'bg-emerald-600 text-white'
                    : 'hover:bg-slate-200 dark:hover:bg-slate-800'
                }`}
              >
                Calibration
              </button>
              <button
                onClick={() => setDark((d) => !d)}
                className="px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 text-sm"
              >
                {dark ? 'Light' : 'Dark'}
              </button>
            </div>
          </div>
        </header>

        <main className="flex-1 max-w-6xl w-full mx-auto px-4 py-6 space-y-6">
          <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-700 dark:text-emerald-300">
            Privacy: All video processing runs locally on your machine. Nothing is uploaded, and
            nothing is stored unless you press Record.
          </div>

          {errorMsg && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-500">
              {errorMsg}
            </div>
          )}

          {tab === 'calibration' ? (
            <CalibrationView currentCameraBpm={isPoor ? null : telemetry.bpm} />
          ) : (
            <>
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div className="lg:col-span-7 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold">Live Camera Preview & ROI Overlay</span>
                    <div className="flex gap-2">
                      {!running ? (
                        <button
                          onClick={startCamera}
                          className="rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white px-3 py-1.5 text-sm font-medium"
                        >
                          Start Camera
                        </button>
                      ) : (
                        <button
                          onClick={stopCamera}
                          className="rounded-lg bg-slate-700 hover:bg-slate-600 text-white px-3 py-1.5 text-sm font-medium"
                        >
                          Stop Camera
                        </button>
                      )}
                      <button
                        onClick={toggleRecord}
                        disabled={!running}
                        className={`rounded-lg px-3 py-1.5 text-sm font-medium disabled:opacity-40 ${
                          recording
                            ? 'bg-rose-600 text-white'
                            : 'border border-slate-300 dark:border-slate-700'
                        }`}
                      >
                        {recording ? 'Stop Record' : 'Record'}
                      </button>
                    </div>
                  </div>

                  <div className="relative aspect-video bg-slate-900 rounded-lg overflow-hidden">
                    <video ref={videoRef} muted playsInline className="w-full h-full object-cover" />
                    <canvas
                      ref={overlayRef}
                      className="absolute inset-0 w-full h-full pointer-events-none"
                    />
                  </div>
                  {savedPath && (
                    <p className="text-xs text-emerald-500">Saved local recording: {savedPath}</p>
                  )}
                </div>

                <div className="lg:col-span-5 space-y-4">
                  <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5">
                    <div className="flex items-center justify-between mb-3">
                      <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Signal Quality Index
                      </span>
                      <span className={`text-xs font-bold px-2.5 py-1 rounded-full border ${badgeClasses}`}>
                        {isBuffering
                          ? `CALIBRATING (${Math.min(100, Math.round((telemetry.buffer_seconds / 4.0) * 100))}%)`
                          : `${telemetry.sqi.label} (${telemetry.sqi.score.toFixed(0)}/100)`}
                      </span>
                    </div>

                    {isBuffering ? (
                      <div className="rounded-lg bg-sky-500/10 border border-sky-500/30 p-4 text-sky-400">
                        <div className="text-lg font-semibold">Buffering Signal...</div>
                        <p className="text-xs mt-1">
                          Collecting initial frames ({telemetry.buffer_seconds.toFixed(1)}s / 4.0s).
                          Hold still facing the camera.
                        </p>
                        <div className="mt-3 h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                          <div
                            className="h-full bg-sky-400 transition-all duration-200"
                            style={{
                              width: `${Math.min(100, (telemetry.buffer_seconds / 4.0) * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                    ) : isPoor ? (
                      <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 p-4 text-rose-500">
                        <div className="text-lg font-bold">Unreliable Signal (POOR)</div>
                        <p className="text-xs mt-1">
                          Hold still, face the camera, and improve lighting. Reading suppressed.
                        </p>
                        {telemetry.sqi.reasons.length > 0 && (
                          <p className="text-xs mt-2 opacity-80">
                            {telemetry.sqi.reasons.join(' • ')}
                          </p>
                        )}
                      </div>
                    ) : (
                      <div className="flex items-center justify-between gap-4">
                        <div>
                          <div className="text-xs text-slate-500">Estimated Heart Rate</div>
                          <div className="text-5xl font-bold tracking-tight mt-1">
                            {telemetry.bpm ?? '--'}{' '}
                            <span className="text-lg font-normal text-slate-400">BPM</span>
                          </div>
                        </div>
                        <div className="relative w-20 h-20 flex items-center justify-center">
                          <svg className="w-20 h-20 -rotate-90" viewBox="0 0 80 80">
                            <circle
                              cx="40"
                              cy="40"
                              r="32"
                              fill="none"
                              stroke="currentColor"
                              className="text-slate-200 dark:text-slate-800"
                              strokeWidth="6"
                            />
                            <circle
                              cx="40"
                              cy="40"
                              r="32"
                              fill="none"
                              stroke={telemetry.sqi.label === 'GOOD' ? '#10b981' : '#22d3ee'}
                              strokeWidth="6"
                              strokeLinecap="round"
                              strokeDasharray={2 * Math.PI * 32}
                              strokeDashoffset={
                                2 * Math.PI * 32 * (1 - Math.min(100, telemetry.sqi.score) / 100)
                              }
                            />
                          </svg>
                          <span className="absolute text-sm font-bold font-mono">
                            {telemetry.sqi.score.toFixed(0)}%
                          </span>
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="grid grid-cols-3 gap-3">
                    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
                      <div className="text-xs text-slate-500">RMSSD</div>
                      <div className="text-xl font-bold mt-1">
                        {isPoor || telemetry.rmssd_ms === null ? '--' : `${telemetry.rmssd_ms} ms`}
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
                      <div className="text-xs text-slate-500">SDNN</div>
                      <div className="text-xl font-bold mt-1">
                        {isPoor || telemetry.sdnn_ms === null ? '--' : `${telemetry.sdnn_ms} ms`}
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
                      <div className="text-xs text-slate-500">Resp. Rate</div>
                      <div className="text-xl font-bold mt-1">
                        {isPoor || telemetry.respiration_rpm === null
                          ? '--'
                          : `${telemetry.respiration_rpm} rpm`}
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <WaveformChart samples={telemetry.waveform} isPoor={isPoor} />
            </>
          )}
        </main>

        <footer className="border-t border-slate-200 dark:border-slate-800 py-3 text-center text-xs text-slate-500">
          Wellness estimate only, not a medical device.
        </footer>
      </div>
    </div>
  );
}

export default App;
