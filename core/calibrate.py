"""Startup 5-second baseline calibration for open-eye EAR, neutral head turn, and head-down ratio."""
import math
import statistics

from core.config import (
    CALIBRATION_DURATION_SEC,
    CALIBRATION_EAR_CLAMP,
    CALIBRATION_EAR_FACTOR,
    CALIBRATION_HEAD_DOWN_RANGE,
    CALIBRATION_MIN_BASELINE_EAR,
    CALIBRATION_MIN_SAMPLES,
    CALIBRATION_NEUTRAL_TURN_RANGE,
    CALIBRATION_TURN_CLAMP,
    CALIBRATION_TURN_MARGIN,
    DEFAULT_EAR_MIN,
    DEFAULT_HEAD_DOWN_BASELINE,
    DEFAULT_HEAD_DOWN_MARGIN,
    DEFAULT_TURN_MAX,
    DEFAULT_TURN_MIN,
    Thresholds,
)


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    return max(bounds[0], min(bounds[1], value))


class Calibrator:
    """Collects face samples during startup to adapt thresholds to the driver and camera angle."""

    def __init__(
        self,
        duration: float = CALIBRATION_DURATION_SEC,
        min_samples: int = CALIBRATION_MIN_SAMPLES,
        head_down_margin: float = DEFAULT_HEAD_DOWN_MARGIN,
    ) -> None:
        self.duration = max(0.0, float(duration))
        self.min_samples = max(1, int(min_samples))
        self.head_down_margin = max(0.01, float(head_down_margin))
        self.start_time: float | None = None
        self.ear_samples: list[float] = []
        self.turn_samples: list[float] = []
        self.head_down_samples: list[float] = []

    def start(self, now: float) -> None:
        """Start (or restart) calibration at monotonic timestamp `now`."""
        self.start_time = float(now)
        self.ear_samples.clear()
        self.turn_samples.clear()
        self.head_down_samples.clear()

    def add_sample(
        self,
        ear_value: float,
        turn_value: float,
        head_down_value: float | None = None,
    ) -> None:
        """Record a valid frame's EAR, head-turn, and head-down ratio during calibration."""
        if math.isfinite(ear_value) and ear_value > 0.0:
            self.ear_samples.append(ear_value)
        if math.isfinite(turn_value):
            self.turn_samples.append(turn_value)
        if head_down_value is not None and math.isfinite(head_down_value):
            self.head_down_samples.append(head_down_value)

    def elapsed(self, now: float) -> float:
        """Return elapsed seconds since calibration started."""
        if self.start_time is None:
            return 0.0
        return max(0.0, float(now) - self.start_time)

    def remaining(self, now: float) -> float:
        """Return remaining calibration seconds."""
        return max(0.0, self.duration - self.elapsed(now))

    def progress(self, now: float) -> float:
        """Return calibration progress in [0.0, 1.0]."""
        if self.duration <= 1e-6:
            return 1.0
        return min(1.0, self.elapsed(now) / self.duration)

    def is_done(self, now: float) -> bool:
        """Return True once the calibration window has elapsed."""
        if self.start_time is None:
            return False
        return self.elapsed(now) >= self.duration

    def finalize(self) -> Thresholds:
        """Compute calibrated thresholds, falling back to defaults if samples are insufficient."""
        sample_count = min(len(self.ear_samples), len(self.turn_samples))
        if sample_count < self.min_samples:
            return Thresholds.defaults(
                sample_count=sample_count,
                head_down_margin=self.head_down_margin,
            )

        # Median ignores brief blinks or quick head twitches during calibration.
        baseline_ear = statistics.median(self.ear_samples)
        neutral_turn = statistics.median(self.turn_samples)

        ear_ok = baseline_ear >= CALIBRATION_MIN_BASELINE_EAR
        ear_min = (
            _clamp(baseline_ear * CALIBRATION_EAR_FACTOR, CALIBRATION_EAR_CLAMP)
            if ear_ok
            else DEFAULT_EAR_MIN
        )

        lo_neutral, hi_neutral = CALIBRATION_NEUTRAL_TURN_RANGE
        turn_ok = lo_neutral <= neutral_turn <= hi_neutral
        if turn_ok:
            turn_min = _clamp(neutral_turn - CALIBRATION_TURN_MARGIN, CALIBRATION_TURN_CLAMP)
            turn_max = _clamp(neutral_turn + CALIBRATION_TURN_MARGIN, CALIBRATION_TURN_CLAMP)
        else:
            turn_min, turn_max = DEFAULT_TURN_MIN, DEFAULT_TURN_MAX

        hd_baseline = DEFAULT_HEAD_DOWN_BASELINE
        hd_ok = False
        if len(self.head_down_samples) >= self.min_samples:
            cand_hd = statistics.median(self.head_down_samples)
            hd_lo, hd_hi = CALIBRATION_HEAD_DOWN_RANGE
            if hd_lo <= cand_hd <= hd_hi:
                hd_baseline = cand_hd
                hd_ok = True

        return Thresholds(
            ear_min=ear_min,
            turn_min=turn_min,
            turn_max=turn_max,
            head_down_baseline=hd_baseline,
            head_down_margin=self.head_down_margin,
            head_down_max=hd_baseline + self.head_down_margin,
            baseline_ear=baseline_ear if ear_ok else None,
            neutral_turn=neutral_turn if turn_ok else None,
            calibrated=ear_ok or turn_ok or hd_ok,
            sample_count=sample_count,
        )
