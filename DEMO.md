# PulseLab 60-Second Demo Guide

> Wellness estimate only, not a medical device.

## Prerequisites
1. Build the frontend once: `cd frontend; npm run build; cd ..`
2. Start the local server: `.\tasks.ps1 app`
3. Open `http://127.0.0.1:8000` in Chrome or Edge.

## 60-Second Walkthrough Script
1. **0:00 – 0:10 (Privacy & Start)**: Point out the `"100% On-Device • No Upload"` badge and persistent medical disclaimer footer. Click **Start Camera**.
2. **0:10 – 0:25 (ROI & Steady Reading)**: Sit still in good front lighting. Show the green MediaPipe Face Mesh ROI overlay (forehead + both cheeks), the scrolling BVP waveform, BPM, RMSSD/SDNN, respiration rate, and the **GOOD** SQI badge.
3. **0:25 – 0:40 (SQI Rejection Demo)**: Turn your head or cover the camera briefly. Show the SQI badge drop to **POOR**, suppressing the BPM number and displaying the unreliable-signal warning instead of a false reading.
4. **0:40 – 0:50 (Local Record)**: Return to stillness, click **Record** for 5 seconds, then **Stop Record** to show the local JSON path saved under `results/recordings/`.
5. **0:50 – 0:60 (Calibration Tab)**: Switch to the **Calibration** tab, enter a reference pulse oximeter reading (e.g., `72`), and show the logged camera-vs-reference error table.
