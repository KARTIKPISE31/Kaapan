# KAAPAN 2.0 - Driver drowsiness and distraction alerts

## 1. Theme and problem
Safer Speeds on Rural Roads and Highways. Drowsy or distracted drivers may react too late to hazards.

## 2. Solution overview
A driver-facing camera warns the driver. Intended users: car, bus and truck drivers and fleet operators.

## 3. How it works
Webcam -> OpenCV -> MediaPipe Face Mesh -> eye ratio, mouth ratio, head turn -> time thresholds -> on-screen and audio alert.

## 4. Setup and run (Python 3.9-3.12)
    pip install -r requirements.txt
    python kaapan.py
Press q to quit.

## 5. Data and components
No dataset or trained model of our own; uses the pre-trained MediaPipe Face Mesh. Needs a laptop and webcam.
Credits: MediaPipe (Apache 2.0), OpenCV (Apache 2.0).

## 6. Results and limits
No accuracy testing or road trials yet. Thresholds need calibration. Low light, eyewear and camera angle are expected failure cases.
Not built: phone detection, gaze tracking, rear LED, nearby-driver alerts, ESP32/GPS.
Do not test while driving.

## 7. Demo and pitch
Submitted through the Unstop form.

## 8. Team
Team Winter, Sri Sairam Engineering College, Chennai: Kartik S, Vignesh M, Masthan S.
