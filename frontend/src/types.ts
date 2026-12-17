export type SQILabel = 'GOOD' | 'FAIR' | 'POOR';

export interface SQIState {
  score: number;
  label: SQILabel;
  reasons: string[];
}

export interface TelemetryPayload {
  bpm: number | null;
  rmssd_ms: number | null;
  sdnn_ms: number | null;
  respiration_rpm: number | null;
  sqi: SQIState;
  waveform: number[];
  spectrum?: number[];
  roi_polygons: number[][][];
  mesh_points?: number[][];
  face_detected: boolean;
  buffer_seconds: number;
  recording: boolean;
  mode?: 'classical' | 'neural';
  neural_ready?: boolean;
  neural_loading?: boolean;
}

export interface CalibrationEntry {
  id: number;
  timestamp: string;
  reference_bpm: number;
  camera_bpm: number | null;
  error_bpm: number | null;
  note: string;
}
