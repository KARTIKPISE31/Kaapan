"""Phase 1 unit and smoke tests for ResQ (runs without a webcam)."""
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np
import pytest

from core.alerts import NonBlockingBeep
from core.calibrate import Calibrator
from core.config import (
    DEFAULT_EAR_MIN,
    DEFAULT_TURN_MAX,
    DEFAULT_TURN_MIN,
    Thresholds,
)
from core.features import (
    FaceMetrics,
    HoldTimer,
    ear,
    evaluate_conditions,
    extract_face_metrics,
    head_turn_ratio,
    mar,
    safe_div,
)
from resq import FpsCounter, main, parse_args


@dataclass
class _Lm:
    x: float
    y: float


def _make_fake_landmarks(ear_offset: float = 0.03, mouth_gap: float = 0.01, nose_x: float = 0.50):
    """Create minimal 468-landmark array covering indices used in Phase 1."""
    lms = [_Lm(0.5, 0.5) for _ in range(468)]
    # Left eye [33, 160, 158, 133, 153, 144]
    lms[33] = _Lm(0.30, 0.40)
    lms[133] = _Lm(0.40, 0.40)
    lms[160] = _Lm(0.33, 0.40 - ear_offset)
    lms[144] = _Lm(0.33, 0.40 + ear_offset)
    lms[158] = _Lm(0.37, 0.40 - ear_offset)
    lms[153] = _Lm(0.37, 0.40 + ear_offset)
    # Right eye [362, 385, 387, 263, 373, 380]
    lms[362] = _Lm(0.60, 0.40)
    lms[263] = _Lm(0.70, 0.40)
    lms[385] = _Lm(0.63, 0.40 - ear_offset)
    lms[380] = _Lm(0.63, 0.40 + ear_offset)
    lms[387] = _Lm(0.67, 0.40 - ear_offset)
    lms[373] = _Lm(0.67, 0.40 + ear_offset)
    # Mouth: 13 (top), 14 (bottom), 61 (left), 291 (right)
    lms[61] = _Lm(0.42, 0.70)
    lms[291] = _Lm(0.58, 0.70)
    lms[13] = _Lm(0.50, 0.70 - mouth_gap / 2.0)
    lms[14] = _Lm(0.50, 0.70 + mouth_gap / 2.0)
    # Nose and cheeks: 1 (nose), 234 (left cheek), 454 (right cheek)
    lms[234] = _Lm(0.20, 0.55)
    lms[454] = _Lm(0.80, 0.55)
    lms[1] = _Lm(nose_x, 0.55)
    return lms


def test_safe_div_guards_zero_and_nonfinite():
    assert safe_div(10.0, 2.0) == pytest.approx(5.0)
    assert safe_div(10.0, 0.0, default=-1.0) == -1.0
    assert safe_div(10.0, 1e-9, default=0.5) == 0.5
    assert safe_div(float("nan"), 2.0, default=0.0) == 0.0
    assert safe_div(1.0, float("inf"), default=0.0) == 0.0


def test_feature_ratios_and_zero_division_guards():
    # Degenerate collapsed eye -> returns 0.0 without ZeroDivisionError
    collapsed_eye = [(10.0, 10.0)] * 6
    assert ear(collapsed_eye) == 0.0

    # Open eye
    open_eye = [(0.0, 0.0), (1.0, -1.5), (2.0, -1.5), (3.0, 0.0), (2.0, 1.5), (1.0, 1.5)]
    assert ear(open_eye) == pytest.approx(1.0)

    # Degenerate mouth -> 0.0
    assert mar((5.0, 5.0), (5.0, 5.0), (5.0, 5.0), (5.0, 5.0)) == 0.0
    assert mar((0.0, -3.0), (0.0, 3.0), (-5.0, 0.0), (5.0, 0.0)) == pytest.approx(0.6)

    # Degenerate cheeks -> neutral 0.5
    assert head_turn_ratio((10.0, 0.0), (10.0, 0.0), (10.0, 0.0)) == 0.5
    assert head_turn_ratio((50.0, 0.0), (20.0, 0.0), (80.0, 0.0)) == pytest.approx(0.5)


def test_extract_face_metrics_and_conditions():
    lms = _make_fake_landmarks(ear_offset=0.015, mouth_gap=0.02, nose_x=0.50)
    metrics = extract_face_metrics(lms, width=640, height=480)
    # 640*0.10 = 64 px wide, vertical = 2 * 480*0.015 = 14.4 px -> EAR = (14.4+14.4)/(2*64) = 0.225
    assert 0.20 < metrics.ear < 0.30
    assert metrics.mar < 0.20
    assert metrics.turn_ratio == pytest.approx(0.5)

    # Invalid dimensions guarded
    bad = extract_face_metrics(lms, width=0, height=480)
    assert bad == FaceMetrics(ear=0.0, mar=0.0, turn_ratio=0.5)

    thresholds = Thresholds.defaults()
    normal_state = evaluate_conditions(metrics, thresholds)
    assert all(not v for v in normal_state.values())

    no_face_state = evaluate_conditions(None, thresholds)
    assert no_face_state["FACE NOT VISIBLE"] is True
    assert no_face_state["EYES CLOSED"] is False


def test_hold_timer_requires_continuous_hold():
    timer = HoldTimer(1.5)
    assert timer.update(True, 10.0) is False
    assert timer.update(True, 11.4) is False
    assert timer.update(True, 11.5) is True
    # Brief interruption resets hold
    assert timer.update(False, 11.6) is False
    assert timer.update(True, 12.0) is False
    assert timer.update(True, 13.4) is False
    assert timer.update(True, 13.5) is True


def test_calibrator_learns_thresholds_and_tolerates_blinks():
    cal = Calibrator(duration=5.0, min_samples=15)
    cal.start(100.0)
    assert cal.is_done(104.9) is False
    assert cal.is_done(105.0) is True

    # 18 open-eye samples (~0.32) + 2 brief blinks (~0.10) with slightly off-center neutral turn (0.58)
    for _ in range(18):
        cal.add_sample(0.32, 0.58)
    for _ in range(2):
        cal.add_sample(0.10, 0.58)

    th = cal.finalize()
    assert th.calibrated is True
    assert th.baseline_ear == pytest.approx(0.32)
    assert th.ear_min == pytest.approx(0.32 * 0.72)
    assert th.neutral_turn == pytest.approx(0.58)
    assert th.turn_min == pytest.approx(0.38)
    assert th.turn_max == pytest.approx(0.78)


def test_calibrator_falls_back_to_defaults_on_insufficient_or_closed_samples():
    cal = Calibrator(duration=5.0, min_samples=15)
    cal.start(0.0)
    for _ in range(5):
        cal.add_sample(0.30, 0.50)
    th_few = cal.finalize()
    assert th_few.calibrated is False
    assert th_few.ear_min == DEFAULT_EAR_MIN
    assert th_few.turn_min == DEFAULT_TURN_MIN
    assert th_few.turn_max == DEFAULT_TURN_MAX

    # Eyes closed throughout calibration -> ear_min falls back to default
    cal2 = Calibrator(duration=5.0, min_samples=15)
    cal2.start(0.0)
    for _ in range(20):
        cal2.add_sample(0.12, 0.50)
    th_closed = cal2.finalize()
    assert th_closed.ear_min == DEFAULT_EAR_MIN
    assert th_closed.neutral_turn == pytest.approx(0.50)


def test_non_blocking_beep_does_not_freeze_and_respects_cooldown():
    with NonBlockingBeep(enabled=True, freq_hz=1000, duration_ms=150, cooldown_sec=1.0) as beeper:
        t0 = time.perf_counter()
        assert beeper.trigger(now=10.0) is True
        elapsed = time.perf_counter() - t0
        # Trigger must return near-instantly (<< 150ms beep duration)
        assert elapsed < 0.05
        # Within cooldown window
        assert beeper.trigger(now=10.5) is False
        # After cooldown window
        assert beeper.trigger(now=11.1) is True

    with NonBlockingBeep(enabled=False) as muted:
        assert muted.trigger(now=20.0) is False


def test_fps_counter_handles_zero_dt_and_computes_fps():
    fps = FpsCounter(smoothing=0.5)
    assert fps.tick(1.0) == 0.0
    # Zero delta must not raise ZeroDivisionError
    assert fps.tick(1.0) == 0.0
    # 0.05s per frame = 20 FPS
    assert fps.tick(1.05) == pytest.approx(20.0)
    # Next frame 0.025s = 40 FPS -> smoothed (0.5*20 + 0.5*40) = 30 FPS
    assert fps.tick(1.075) == pytest.approx(30.0)


def test_cli_flags_and_headless_video_smoke(tmp_path):
    clip_path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(
        str(clip_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    assert writer.isOpened()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(10):
        writer.write(blank)
    writer.release()

    args = parse_args(
        [
            "--video",
            str(clip_path),
            "--calibration-sec",
            "0.2",
            "--no-audio",
            "--no-display",
            "--max-frames",
            "8",
        ]
    )
    assert args.no_audio is True
    assert args.no_display is True
    exit_code = main(
        [
            "--video",
            str(clip_path),
            "--calibration-sec",
            "0.2",
            "--no-audio",
            "--no-display",
            "--max-frames",
            "8",
        ]
    )
    assert exit_code == 0
