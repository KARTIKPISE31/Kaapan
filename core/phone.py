"""Non-blocking cell-phone detection and recent-check alert smoothing."""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

import numpy as np

from core.config import (
    DEFAULT_PHONE_INTERVAL,
    DEFAULT_PHONE_MODEL_PATH,
    DEFAULT_PHONE_SCORE_THRESHOLD,
    PHONE_CLEAR_CONSECUTIVE,
    PHONE_CLEAR_TIMEOUT_SEC,
    PHONE_CONFIRM_SEC,
    PHONE_MIN_CHECKS,
    PHONE_MIN_RATIO,
    PHONE_WINDOW_SEC,
)


@dataclass(frozen=True)
class PhoneBox:
    """Single detected cell phone bounding box and confidence score."""

    bbox: tuple[int, int, int, int]
    score: float


@dataclass(frozen=True)
class PhoneDetection:
    """Latest phone detection snapshot for a frame."""

    detected: bool = False
    score: float = 0.0
    boxes: tuple[PhoneBox, ...] = ()
    check_id: int = 0
    ran_inference: bool = False


class PhoneAlertTracker:
    """Raises PHONE USE only if seen in most recent checks for ~1s, and clears quickly when gone."""

    def __init__(
        self,
        confirm_sec: float = PHONE_CONFIRM_SEC,
        window_sec: float = PHONE_WINDOW_SEC,
        min_ratio: float = PHONE_MIN_RATIO,
        min_checks: int = PHONE_MIN_CHECKS,
        clear_consecutive: int = PHONE_CLEAR_CONSECUTIVE,
        clear_timeout_sec: float = PHONE_CLEAR_TIMEOUT_SEC,
    ) -> None:
        self.confirm_sec = max(0.0, float(confirm_sec))
        self.window_sec = max(self.confirm_sec, float(window_sec))
        self.min_ratio = float(min_ratio)
        self.min_checks = max(1, int(min_checks))
        self.clear_consecutive = max(1, int(clear_consecutive))
        self.clear_timeout_sec = max(0.0, float(clear_timeout_sec))

        self._checks: deque[tuple[float, bool]] = deque()
        self._last_check_id = 0
        self._consecutive_false = 0
        self._last_true_time: float | None = None
        self._active = False

    def update(self, detection: PhoneDetection, now: float) -> bool:
        """Update alert state from a PhoneDetection snapshot and return whether PHONE USE is active."""
        if detection.check_id != self._last_check_id:
            self._last_check_id = detection.check_id
            seen = bool(detection.detected)
            self._checks.append((now, seen))

            if seen:
                self._consecutive_false = 0
                self._last_true_time = now
            else:
                self._consecutive_false += 1

            # Clear quickly once phone is absent for consecutive checks
            if self._consecutive_false >= self.clear_consecutive:
                self._active = False
                self._checks.clear()
                return False

        # Also clear quickly if no positive detection has arrived within clear_timeout_sec
        if (
            self._active
            and self._last_true_time is not None
            and (now - self._last_true_time) >= self.clear_timeout_sec
        ):
            self._active = False
            self._checks.clear()
            return False

        cutoff = now - self.window_sec
        while self._checks and self._checks[0][0] < cutoff:
            self._checks.popleft()

        if len(self._checks) < self.min_checks:
            return self._active

        true_times = [ts for ts, flag in self._checks if flag]
        if not true_times:
            self._active = False
            return False

        ratio = len(true_times) / len(self._checks)
        span = now - true_times[0]
        if ratio >= self.min_ratio and span >= self.confirm_sec:
            self._active = True

        return self._active

    @property
    def is_active(self) -> bool:
        """Current PHONE USE alert state."""
        return self._active

    @property
    def recent_ratio(self) -> float:
        """Fraction of recent checks that detected a phone."""
        if not self._checks:
            return 0.0
        return sum(1 for _, flag in self._checks if flag) / len(self._checks)

    def reset(self) -> None:
        """Reset all check history and clear alert."""
        self._checks.clear()
        self._consecutive_false = 0
        self._last_true_time = None
        self._active = False


class PhoneDetector:
    """Runs EfficientDet on the full frame every Nth frame on a background worker thread."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_PHONE_MODEL_PATH,
        score_threshold: float = DEFAULT_PHONE_SCORE_THRESHOLD,
        every_n_frames: int = DEFAULT_PHONE_INTERVAL,
        enabled: bool = True,
        async_mode: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.score_threshold = float(score_threshold)
        self.every_n_frames = max(0, int(every_n_frames))
        self.enabled = bool(enabled) and self.every_n_frames > 0
        self.async_mode = bool(async_mode)

        self._detector: Any = None
        self._mp: Any = None
        self._lock = threading.Lock()
        self._work_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_frame: np.ndarray | None = None
        self._busy = False
        self._check_id = 0
        self._latest_result = PhoneDetection()
        self._thread: threading.Thread | None = None
        self.available = False

        if self.enabled:
            self._init_detector()
            if self.available and self.async_mode:
                self._thread = threading.Thread(
                    target=self._worker,
                    name="resq-phone-detector",
                    daemon=True,
                )
                self._thread.start()

    def _init_detector(self) -> None:
        if not self.model_path.is_file():
            print(
                f"[ResQ] Warning: Phone model not found at {self.model_path}; "
                "phone detection disabled."
            )
            self.enabled = False
            return

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=self.model_path.read_bytes()),
            score_threshold=self.score_threshold,
            max_results=5,
            category_allowlist=["cell phone"],
        )
        self._mp = mp
        self._detector = vision.ObjectDetector.create_from_options(options)
        self.available = True

    def detect_image(self, frame_rgb: np.ndarray) -> PhoneDetection:
        """Run object detection synchronously on a full RGB frame."""
        if not self.available or self._detector is None:
            return PhoneDetection()

        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._detector.detect(mp_image)

        boxes: list[PhoneBox] = []
        h, w = frame_rgb.shape[:2]
        for det in result.detections:
            if not det.categories:
                continue
            score = float(det.categories[0].score)
            box = det.bounding_box
            x1 = max(0, int(box.origin_x))
            y1 = max(0, int(box.origin_y))
            x2 = min(w, int(box.origin_x + box.width))
            y2 = min(h, int(box.origin_y + box.height))
            if x2 > x1 and y2 > y1:
                boxes.append(PhoneBox(bbox=(x1, y1, x2, y2), score=score))

        boxes.sort(key=lambda b: b.score, reverse=True)
        with self._lock:
            self._check_id += 1
            cid = self._check_id

        top_score = boxes[0].score if boxes else 0.0
        return PhoneDetection(
            detected=len(boxes) > 0,
            score=top_score,
            boxes=tuple(boxes),
            check_id=cid,
            ran_inference=True,
        )

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            if not self._work_event.wait(timeout=0.1):
                continue
            self._work_event.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                frame_copy = self._pending_frame
                self._pending_frame = None

            if frame_copy is None:
                with self._lock:
                    self._busy = False
                continue

            try:
                res = self.detect_image(frame_copy)
            except Exception:
                res = PhoneDetection(check_id=self._check_id, ran_inference=False)

            with self._lock:
                self._latest_result = res
                self._busy = False

    def detect(self, frame_rgb: np.ndarray, frame_index: int) -> PhoneDetection:
        """Schedule full-frame inference every Nth frame without blocking the video loop."""
        if not self.enabled or not self.available:
            return PhoneDetection()

        should_run = (frame_index % self.every_n_frames) == 0

        if not self.async_mode:
            if should_run:
                self._latest_result = self.detect_image(frame_rgb)
                return self._latest_result
            return PhoneDetection(
                detected=self._latest_result.detected,
                score=self._latest_result.score,
                boxes=self._latest_result.boxes,
                check_id=self._latest_result.check_id,
                ran_inference=False,
            )

        with self._lock:
            if should_run and not self._busy:
                self._busy = True
                self._pending_frame = frame_rgb.copy()
                self._work_event.set()
            latest = self._latest_result

        return PhoneDetection(
            detected=latest.detected,
            score=latest.score,
            boxes=latest.boxes,
            check_id=latest.check_id,
            ran_inference=False,
        )

    def close(self) -> None:
        """Stop the worker thread and release MediaPipe ObjectDetector resources."""
        self._stop_event.set()
        self._work_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._detector is not None:
            self._detector.close()
            self._detector = None
            self.available = False

    def __enter__(self) -> "PhoneDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
