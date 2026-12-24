"""Tests for HEAD DOWN landmark ratio, calibration, smoothing, hold/clear, and face-lost fallback."""
from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from core.calibrate import Calibrator
from core.config import DEFAULT_HEAD_DOWN_MARGIN, Thresholds
from core.features import (
    HeadDownTracker,
    HoldTimer,
    evaluate_conditions,
    extract_face_metrics,
    head_down_ratio,
)
from resq import main, parse_args


@dataclass
class _Lm:
    x: float
    y: float


def _make_landmarks(eye_y: float = 0.35, nose_y: float = 0.50, chin_y: float = 0.80):
    lms = [_Lm(0.5, 0.5) for _ in range(468)]
    lms[33] = _Lm(0.30, eye_y)
    lms[133] = _Lm(0.40, eye_y)
    lms[362] = _Lm(0.60, eye_y)
    lms[263] = _Lm(0.70, eye_y)
    lms[160] = _Lm(0.33, eye_y - 0.02)
    lms[144] = _Lm(0.33, eye_y + 0.02)
    lms[158] = _Lm(0.37, eye_y - 0.02)
    lms[153] = _Lm(0.37, eye_y + 0.02)
    lms[385] = _Lm(0.63, eye_y - 0.02)
    lms[380] = _Lm(0.63, eye_y + 0.02)
    lms[387] = _Lm(0.67, eye_y - 0.02)
    lms[373] = _Lm(0.67, eye_y + 0.02)
    lms[61] = _Lm(0.42, 0.68)
    lms[291] = _Lm(0.58, 0.68)
    lms[13] = _Lm(0.50, 0.675)
    lms[14] = _Lm(0.50, 0.685)
    lms[234] = _Lm(0.20, 0.52)
    lms[454] = _Lm(0.80, 0.52)
    lms[1] = _Lm(0.50, nose_y)
    lms[152] = _Lm(0.50, chin_y)
    return lms


def test_head_down_ratio_rises_when_tilted_and_guards_zero_division():
    # Neutral: (0.50 - 0.35) / (0.80 - 0.35) = 0.15 / 0.45 = 0.333
    neutral = extract_face_metrics(_make_landmarks(eye_y=0.35, nose_y=0.50, chin_y=0.80), 640, 480)
    assert neutral.head_down_ratio == pytest.approx(1.0 / 3.0)

    # Head tilted forward: nose drops closer to chin -> ratio rises
    tilted = extract_face_metrics(_make_landmarks(eye_y=0.38, nose_y=0.58, chin_y=0.80), 640, 480)
    assert tilted.head_down_ratio > neutral.head_down_ratio

    # Zero chin-to-eye span guarded safely
    assert head_down_ratio((100.0, 200.0), (100.0, 200.0), (100.0, 200.0)) == pytest.approx(0.35)


def test_calibrator_learns_head_down_baseline_with_configurable_margin():
    cal = Calibrator(duration=5.0, min_samples=15, head_down_margin=0.07)
    cal.start(0.0)
    for _ in range(20):
        cal.add_sample(0.30, 0.50, head_down_value=0.34)
    th = cal.finalize()
    assert th.calibrated is True
    assert th.head_down_baseline == pytest.approx(0.34)
    assert th.head_down_margin == pytest.approx(0.07)
    assert th.head_down_max == pytest.approx(0.41)


def test_head_down_tracker_smooths_alerts_at_1_5s_and_clears_on_lift_or_face_lost():
    tracker = HeadDownTracker(hold_sec=1.5, smooth_window=5)
    threshold = 0.42

    # Single outlier spike among normal frames must NOT exceed threshold after smoothing
    for t in (0.0, 0.1, 0.2, 0.3):
        assert tracker.update(0.33, threshold, t) is False
    assert tracker.update(0.55, threshold, 0.4) is False
    assert tracker.smoothed_ratio < threshold

    # Sustained head-down for >= 1.5s triggers alert
    tracker.reset()
    for t in (1.0, 1.2, 1.4, 1.6, 2.0, 2.4):
        assert tracker.update(0.48, threshold, t) is False
    assert tracker.update(0.48, threshold, 2.55) is True

    # Lifting head back to neutral clears alert immediately once smoothed ratio <= threshold
    for t in (2.6, 2.65, 2.7, 2.75):
        tracker.update(0.32, threshold, t)
    assert tracker.update(0.32, threshold, 2.8) is False

    # If face is lost (metrics=None), HEAD DOWN clears and FACE NOT VISIBLE triggers after hold
    tracker.reset()
    assert tracker.update(0.48, threshold, 5.0) is False
    assert tracker.update(0.48, threshold, 6.6) is True
    assert tracker.update(None, threshold, 6.7) is False

    face_timer = HoldTimer(2.0)
    assert face_timer.update(evaluate_conditions(None, Thresholds.defaults())["FACE NOT VISIBLE"], 6.7) is False
    assert face_timer.update(evaluate_conditions(None, Thresholds.defaults())["FACE NOT VISIBLE"], 8.8) is True


def test_head_down_margin_flag_and_debug_smoke(tmp_path):
    args = parse_args(["--head-down-margin", "0.10", "--debug"])
    assert args.head_down_margin == pytest.approx(0.10)
    assert args.debug is True

    defaults = parse_args([])
    assert defaults.head_down_margin == pytest.approx(DEFAULT_HEAD_DOWN_MARGIN)

    clip_path = tmp_path / "hd_smoke.avi"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (640, 480))
    assert writer.isOpened()
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(8):
        writer.write(blank)
    writer.release()

    code = main(
        [
            "--video",
            str(clip_path),
            "--no-calibrate",
            "--head-down-margin",
            "0.09",
            "--debug",
            "--no-audio",
            "--no-display",
            "--max-frames",
            "6",
        ]
    )
    assert code == 0
