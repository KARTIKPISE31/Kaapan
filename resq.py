"""ResQ: Detect. Alert. Protect.

Entry point for real-time driver drowsiness and distraction detection.
Press 'q' in the video window to quit.
"""
import argparse
import sys
import time
from typing import Sequence

from core.alerts import NonBlockingBeep
from core.calibrate import Calibrator
from core.config import (
    APP_NAME,
    APP_TAGLINE,
    CALIBRATION_DURATION_SEC,
    WINDOW_TITLE,
    Thresholds,
)
from core.features import (
    FaceMetrics,
    HoldTimer,
    evaluate_conditions,
    extract_face_metrics,
)


class FpsCounter:
    """Exponentially smoothed FPS counter guarded against zero time deltas."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self._last_time: float | None = None
        self.fps: float = 0.0

    def tick(self, now: float | None = None) -> float:
        """Advance frame clock and return smoothed FPS."""
        current = time.monotonic() if now is None else now
        if self._last_time is None:
            self._last_time = current
            return self.fps

        dt = current - self._last_time
        self._last_time = current
        if dt <= 1e-6:
            return self.fps

        instant_fps = 1.0 / dt
        if self.fps <= 0.0:
            self.fps = instant_fps
        else:
            self.fps = self.smoothing * self.fps + (1.0 - self.smoothing) * instant_fps
        return self.fps


def build_parser() -> argparse.ArgumentParser:
    """Build command-line argument parser for ResQ."""
    parser = argparse.ArgumentParser(
        prog="resq.py",
        description=f"{APP_NAME} ({APP_TAGLINE}) - Driver drowsiness and distraction detection.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Optional video file path to run instead of a live webcam.",
    )
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Skip startup 5-second calibration and use default thresholds.",
    )
    parser.add_argument(
        "--calibration-sec",
        type=float,
        default=CALIBRATION_DURATION_SEC,
        help=f"Startup calibration duration in seconds (default: {CALIBRATION_DURATION_SEC}).",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable audio beep alerts.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening an OpenCV GUI window (useful for headless testing).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop automatically after processing N frames.",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    return build_parser().parse_args(argv)


def _draw_fps(cv2, frame, fps: float) -> None:
    h, w = frame.shape[:2]
    text = f"FPS: {fps:.1f}"
    text_x = max(10, w - 135)
    cv2.putText(frame, text, (text_x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)


def _draw_calibration_overlay(
    cv2,
    frame,
    calibrator: Calibrator,
    metrics: FaceMetrics | None,
    now: float,
) -> None:
    h, w = frame.shape[:2]
    rem = calibrator.remaining(now)
    progress = calibrator.progress(now)

    cv2.putText(
        frame,
        f"CALIBRATING ({rem:.1f}s): Look straight ahead, eyes open",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )
    if metrics is not None:
        status = f"EAR {metrics.ear:.2f}  TURN {metrics.turn_ratio:.2f}  samples={len(calibrator.ear_samples)}"
        color = (255, 255, 0)
    else:
        status = "Face not detected - center face in camera"
        color = (0, 140, 255)
    cv2.putText(frame, status, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    bar_x1, bar_y1 = 10, 75
    bar_x2, bar_y2 = max(110, w - 10), 91
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (180, 180, 180), 1)
    fill_x2 = bar_x1 + int((bar_x2 - bar_x1) * progress)
    cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x2, bar_y2), (0, 220, 120), -1)


def _draw_monitoring_overlay(
    cv2,
    frame,
    metrics: FaceMetrics | None,
    thresholds: Thresholds,
    alerts: list[str],
) -> None:
    mode = "CAL" if thresholds.calibrated else "DEF"
    if metrics is not None:
        info = f"[{mode}] EAR {metrics.ear:.2f} (<{thresholds.ear_min:.2f})  MAR {metrics.mar:.2f}  TURN {metrics.turn_ratio:.2f}"
    else:
        info = f"[{mode}] FACE NOT DETECTED"

    cv2.putText(frame, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
    for idx, alert_name in enumerate(alerts):
        cv2.putText(
            frame,
            f"ALERT: {alert_name}",
            (10, 68 + 34 * idx),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            2,
        )


def _print_threshold_summary(thresholds: Thresholds) -> None:
    if thresholds.calibrated:
        print(
            f"[{APP_NAME}] Calibrated ({thresholds.sample_count} samples): "
            f"EAR_MIN={thresholds.ear_min:.3f}, "
            f"TURN=[{thresholds.turn_min:.3f}, {thresholds.turn_max:.3f}]"
        )
    else:
        print(
            f"[{APP_NAME}] Using default thresholds ({thresholds.sample_count} samples): "
            f"EAR_MIN={thresholds.ear_min:.3f}, "
            f"TURN=[{thresholds.turn_min:.3f}, {thresholds.turn_max:.3f}]"
        )


def run(args: argparse.Namespace) -> int:
    """Run the ResQ detection loop. Returns process exit code."""
    import cv2
    import mediapipe as mp

    source = args.video if args.video is not None else args.camera
    cam = cv2.VideoCapture(source)
    if not cam.isOpened():
        target = args.video if args.video is not None else f"camera {args.camera}"
        print(f"[{APP_NAME}] Error: Could not open {target}.", file=sys.stderr)
        return 1

    face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    beeper = NonBlockingBeep(enabled=not args.no_audio)
    fps_counter = FpsCounter()

    calibrating = not args.no_calibrate and args.calibration_sec > 0.0
    calibrator = Calibrator(duration=args.calibration_sec)
    thresholds = Thresholds.defaults()
    timers = {name: HoldTimer(hold) for name, hold in thresholds.hold_times.items()}

    if calibrating:
        calibrator.start(time.monotonic())
        print(f"[{APP_NAME}] Starting {args.calibration_sec:.1f}s calibration...")
    else:
        _print_threshold_summary(thresholds)

    frame_count = 0
    try:
        while True:
            if args.max_frames is not None and frame_count >= args.max_frames:
                break

            ok, frame = cam.read()
            if not ok or frame is None:
                break
            frame_count += 1

            now = time.monotonic()
            fps = fps_counter.tick(now)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            metrics: FaceMetrics | None = None
            if result.multi_face_landmarks:
                metrics = extract_face_metrics(
                    result.multi_face_landmarks[0].landmark,
                    w,
                    h,
                )

            if calibrating:
                if metrics is not None:
                    calibrator.add_sample(metrics.ear, metrics.turn_ratio)
                _draw_calibration_overlay(cv2, frame, calibrator, metrics, now)
                if calibrator.is_done(now):
                    thresholds = calibrator.finalize()
                    calibrating = False
                    _print_threshold_summary(thresholds)
            else:
                state = evaluate_conditions(metrics, thresholds)
                alerts = [name for name, timer in timers.items() if timer.update(state[name], now)]
                _draw_monitoring_overlay(cv2, frame, metrics, thresholds, alerts)
                if alerts:
                    beeper.trigger(now)

            _draw_fps(cv2, frame, fps)

            if not args.no_display:
                cv2.imshow(WINDOW_TITLE, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cam.release()
        face_mesh.close()
        beeper.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
