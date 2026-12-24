"""Phone detection and simplified CLI tests for ResQ (runs without a webcam)."""
import time

import cv2
import numpy as np
import pytest

from core.config import DEFAULT_PHONE_INTERVAL, DEFAULT_PHONE_SCORE_THRESHOLD
from core.phone import PhoneAlertTracker, PhoneBox, PhoneDetection, PhoneDetector
from resq import main, parse_args


def test_phone_alert_tracker_requires_majority_for_1s_and_clears_quickly():
    tracker = PhoneAlertTracker(
        confirm_sec=1.0,
        window_sec=1.3,
        min_ratio=0.60,
        min_checks=3,
        clear_consecutive=2,
        clear_timeout_sec=0.6,
    )

    # Single false positive must NOT alert
    assert tracker.update(PhoneDetection(detected=True, score=0.45, check_id=1), 0.0) is False
    assert tracker.update(PhoneDetection(detected=False, check_id=2), 0.2) is False
    assert tracker.update(PhoneDetection(detected=False, check_id=3), 0.4) is False

    # Majority detections over >= 1.0s (even with 1 brief miss flicker) triggers alert
    assert tracker.update(PhoneDetection(detected=True, score=0.50, check_id=4), 1.0) is False
    assert tracker.update(PhoneDetection(detected=True, score=0.52, check_id=5), 1.25) is False
    assert tracker.update(PhoneDetection(detected=False, check_id=6), 1.50) is False
    assert tracker.update(PhoneDetection(detected=True, score=0.48, check_id=7), 1.75) is False
    assert tracker.update(PhoneDetection(detected=True, score=0.55, check_id=8), 2.05) is True

    # Repeated calls with same check_id before timeout keep alert ON
    assert tracker.update(PhoneDetection(detected=True, score=0.55, check_id=8), 2.20) is True

    # Clears quickly after 2 consecutive negative checks
    assert tracker.update(PhoneDetection(detected=False, check_id=9), 2.30) is True
    assert tracker.update(PhoneDetection(detected=False, check_id=10), 2.45) is False


def test_phone_alert_tracker_clears_on_timeout():
    tracker = PhoneAlertTracker(confirm_sec=1.0, clear_timeout_sec=0.6)
    tracker.update(PhoneDetection(detected=True, check_id=1), 0.0)
    tracker.update(PhoneDetection(detected=True, check_id=2), 0.4)
    tracker.update(PhoneDetection(detected=True, check_id=3), 0.8)
    assert tracker.update(PhoneDetection(detected=True, check_id=4), 1.05) is True

    # No new positive check for >= 0.6s clears even without 2 negative checks
    assert tracker.update(PhoneDetection(detected=True, check_id=4), 1.70) is False


def test_phone_detector_sync_interval_and_async_nonblocking(tmp_path):
    blank_rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    # Synchronous mode checks exact every_n_frames cadence
    with PhoneDetector(score_threshold=0.35, every_n_frames=4, enabled=True, async_mode=False) as det:
        assert det.available is True
        assert det.score_threshold == pytest.approx(0.35)
        r0 = det.detect(blank_rgb, frame_index=0)
        r1 = det.detect(blank_rgb, frame_index=1)
        r3 = det.detect(blank_rgb, frame_index=3)
        r4 = det.detect(blank_rgb, frame_index=4)
        assert r0.ran_inference is True
        assert r0.check_id == 1
        assert r1.ran_inference is False
        assert r1.check_id == 1
        assert r3.ran_inference is False
        assert r4.ran_inference is True
        assert r4.check_id == 2

    # Async mode returns immediately without freezing the video loop
    with PhoneDetector(score_threshold=0.35, every_n_frames=4, enabled=True, async_mode=True) as async_det:
        t0 = time.perf_counter()
        for idx in range(12):
            async_det.detect(blank_rgb, frame_index=idx)
        elapsed = time.perf_counter() - t0
        # 12 frames of detect() must take a tiny fraction of a single 128ms inference
        assert elapsed < 0.05

        # Wait briefly for background check to finish
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            snap = async_det.detect(blank_rgb, frame_index=1)
            if snap.check_id >= 1:
                break
            time.sleep(0.02)
        assert snap.check_id >= 1

    # Missing model disables gracefully
    missing = PhoneDetector(model_path=tmp_path / "missing.tflite", enabled=True)
    assert missing.available is False
    assert missing.detect(blank_rgb, 0).detected is False


def test_phone_box_dataclass():
    det = PhoneDetection(
        detected=True,
        score=0.61,
        boxes=(PhoneBox(bbox=(10, 20, 100, 200), score=0.61), PhoneBox(bbox=(5, 5, 40, 80), score=0.41)),
        check_id=3,
    )
    assert len(det.boxes) == 2
    assert det.boxes[0].score == pytest.approx(0.61)


def test_debug_and_phone_cli_flags_smoke(tmp_path):
    clip_path = tmp_path / "phone_debug_smoke.avi"
    writer = cv2.VideoWriter(
        str(clip_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (640, 480),
    )
    assert writer.isOpened()
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(10):
        writer.write(blank)
    writer.release()

    defaults = parse_args([])
    assert defaults.phone_interval == DEFAULT_PHONE_INTERVAL
    assert defaults.phone_score == pytest.approx(DEFAULT_PHONE_SCORE_THRESHOLD)

    args = parse_args(["--debug", "--phone-score", "0.35", "--phone-interval", "4"])
    assert args.debug is True
    assert args.phone_score == pytest.approx(0.35)
    assert args.phone_interval == 4

    code = main(
        [
            "--video",
            str(clip_path),
            "--no-calibrate",
            "--phone-interval",
            "4",
            "--phone-score",
            "0.35",
            "--debug",
            "--no-audio",
            "--no-display",
            "--max-frames",
            "8",
        ]
    )
    assert code == 0
