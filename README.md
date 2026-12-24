# ResQ - Detect. Alert. Protect.

Driver drowsiness and distraction detection (RESQ'26 Crisis to Creation, Problem Statement 05).

## 1. Theme and problem
Safer Speeds on Rural Roads and Highways. Drowsy or distracted drivers may react too late to hazards.

## 2. Solution overview
A driver-facing camera warns the driver. Intended users: car, bus and truck drivers and fleet operators.

## 3. How it works
Webcam -> OpenCV -> MediaPipe Face Mesh + EfficientDet-Lite0 -> 5-second startup calibration -> eye ratio (EAR), mouth ratio (MAR), head turn ratio, head-down ratio, face visibility, and phone detection -> hold/confirmation timers -> on-screen alert + non-blocking audio beep + live FPS.

## 4. Setup and run (Python 3.11)
    pip install -r requirements.txt
    python resq.py
Press `q` to quit.

Optional flags:
- `--no-calibrate` to skip the 5-second startup calibration and use defaults
- `--head-down-margin 0.08` to configure the margin above calibrated baseline for `HEAD DOWN`
- `--phone-interval 4` to run phone detection every N frames (`0` disables it)
- `--phone-score 0.35` to configure the phone confidence threshold
- `--debug` to show cell phone boxes/scores and head-down ratio/baseline/threshold
- `--no-audio` to disable beep alerts
- `--camera 0` to choose a webcam index
- `--video path/to/clip.mp4` to run on a recorded clip

## 5. Data and components
Uses pre-trained MediaPipe Face Mesh and EfficientDet-Lite0 (`models/efficientdet_lite0.tflite`). Needs a laptop and webcam.
Credits: MediaPipe (Apache 2.0), OpenCV (Apache 2.0).

## 6. Results and limits
No accuracy testing or road trials yet. Low light, eyewear and camera angle are expected failure cases.
Do not test while driving; all testing must be seated or in a parked vehicle.

## 7. Team
Team Winter, Sri Sairam Engineering College, Chennai: Kartik S, Vignesh M, Masthan S.
