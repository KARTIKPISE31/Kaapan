"""Facial feature calculations and hold timers for ResQ."""
from dataclasses import dataclass
import math
from typing import Any, Sequence

from core.config import (
    LEFT_CHEEK_IDX,
    LEFT_EYE_IDX,
    MOUTH_BOTTOM_IDX,
    MOUTH_LEFT_IDX,
    MOUTH_RIGHT_IDX,
    MOUTH_TOP_IDX,
    NOSE_TIP_IDX,
    RIGHT_CHEEK_IDX,
    RIGHT_EYE_IDX,
    Thresholds,
)

Point2D = tuple[float, float]


@dataclass(frozen=True)
class FaceMetrics:
    """Per-frame facial measurements extracted from face landmarks."""

    ear: float
    mar: float
    turn_ratio: float


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide numerator by denominator, returning default on zero or non-finite input."""
    if not (math.isfinite(numerator) and math.isfinite(denominator)):
        return default
    if abs(denominator) <= 1e-6:
        return default
    result = numerator / denominator
    return result if math.isfinite(result) else default


def ear(eye_points: Sequence[Point2D]) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 eye landmarks [p0..p5]."""
    if len(eye_points) < 6:
        return 0.0
    vertical = math.dist(eye_points[1], eye_points[5]) + math.dist(eye_points[2], eye_points[4])
    horizontal = 2.0 * math.dist(eye_points[0], eye_points[3])
    return safe_div(vertical, horizontal, default=0.0)


def mar(
    mouth_top: Point2D,
    mouth_bottom: Point2D,
    mouth_left: Point2D,
    mouth_right: Point2D,
) -> float:
    """Compute Mouth Aspect Ratio (MAR) from vertical and horizontal mouth corners."""
    vertical = math.dist(mouth_top, mouth_bottom)
    horizontal = math.dist(mouth_left, mouth_right)
    return safe_div(vertical, horizontal, default=0.0)


def head_turn_ratio(
    nose_tip: Point2D,
    left_cheek: Point2D,
    right_cheek: Point2D,
) -> float:
    """Compute horizontal nose position ratio between left and right cheeks (~0.5 is centered)."""
    cheek_span = right_cheek[0] - left_cheek[0]
    return safe_div(nose_tip[0] - left_cheek[0], cheek_span, default=0.5)


def extract_face_metrics(landmarks: Sequence[Any], width: int, height: int) -> FaceMetrics:
    """Extract EAR, MAR, and head turn ratio from MediaPipe-style normalized landmarks."""
    if width <= 0 or height <= 0:
        return FaceMetrics(ear=0.0, mar=0.0, turn_ratio=0.5)

    def pt(index: int) -> Point2D:
        lm = landmarks[index]
        return (float(lm.x) * width, float(lm.y) * height)

    left_ear = ear([pt(i) for i in LEFT_EYE_IDX])
    right_ear = ear([pt(i) for i in RIGHT_EYE_IDX])
    avg_ear = (left_ear + right_ear) / 2.0

    mouth_ratio = mar(
        pt(MOUTH_TOP_IDX),
        pt(MOUTH_BOTTOM_IDX),
        pt(MOUTH_LEFT_IDX),
        pt(MOUTH_RIGHT_IDX),
    )
    turn = head_turn_ratio(pt(NOSE_TIP_IDX), pt(LEFT_CHEEK_IDX), pt(RIGHT_CHEEK_IDX))
    return FaceMetrics(ear=avg_ear, mar=mouth_ratio, turn_ratio=turn)


def evaluate_conditions(metrics: FaceMetrics | None, thresholds: Thresholds) -> dict[str, bool]:
    """Evaluate active drowsiness/distraction conditions for a single frame."""
    state = {name: False for name in thresholds.hold_times}
    if metrics is None:
        state["FACE NOT VISIBLE"] = True
        return state

    state["EYES CLOSED"] = metrics.ear < thresholds.ear_min
    state["YAWNING"] = metrics.mar > thresholds.mar_max
    state["LOOKING AWAY"] = not (thresholds.turn_min < metrics.turn_ratio < thresholds.turn_max)
    return state


class HoldTimer:
    """Becomes True once a condition remains active continuously for `hold` seconds."""

    def __init__(self, hold: float) -> None:
        self.hold = max(0.0, float(hold))
        self.start: float | None = None

    def update(self, active: bool, now: float) -> bool:
        """Update timer state at timestamp `now` and return whether threshold duration is met."""
        if not active:
            self.start = None
            return False
        if self.start is None:
            self.start = now
        return (now - self.start) >= self.hold

    def reset(self) -> None:
        """Clear accumulated hold time."""
        self.start = None
