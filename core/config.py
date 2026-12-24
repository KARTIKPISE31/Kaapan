"""Central configuration and default thresholds for ResQ."""
from dataclasses import dataclass, field


APP_NAME = "ResQ"
APP_TAGLINE = "Detect. Alert. Protect."
WINDOW_TITLE = f"{APP_NAME} - {APP_TAGLINE}"

# MediaPipe Face Mesh landmark indices
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_TOP_IDX = 13
MOUTH_BOTTOM_IDX = 14
MOUTH_LEFT_IDX = 61
MOUTH_RIGHT_IDX = 291
NOSE_TIP_IDX = 1
LEFT_CHEEK_IDX = 234
RIGHT_CHEEK_IDX = 454

# Default fallback thresholds (used if calibration is skipped or has too few samples)
DEFAULT_EAR_MIN = 0.21
DEFAULT_MAR_MAX = 0.60
DEFAULT_TURN_MIN = 0.30
DEFAULT_TURN_MAX = 0.70

DEFAULT_HOLD_TIMES = {
    "EYES CLOSED": 1.5,
    "YAWNING": 1.0,
    "LOOKING AWAY": 2.0,
    "FACE NOT VISIBLE": 2.0,
}

# Startup calibration parameters
CALIBRATION_DURATION_SEC = 5.0
CALIBRATION_MIN_SAMPLES = 15
CALIBRATION_EAR_FACTOR = 0.72
CALIBRATION_EAR_CLAMP = (0.15, 0.32)
CALIBRATION_MIN_BASELINE_EAR = 0.16
CALIBRATION_TURN_MARGIN = 0.20
CALIBRATION_NEUTRAL_TURN_RANGE = (0.20, 0.80)
CALIBRATION_TURN_CLAMP = (0.05, 0.95)

# Non-blocking audio alert parameters
ALERT_BEEP_FREQ_HZ = 1500
ALERT_BEEP_DURATION_MS = 200
ALERT_BEEP_COOLDOWN_SEC = 0.8


@dataclass(frozen=True)
class Thresholds:
    """Active detection thresholds, either calibrated or default fallback."""

    ear_min: float = DEFAULT_EAR_MIN
    mar_max: float = DEFAULT_MAR_MAX
    turn_min: float = DEFAULT_TURN_MIN
    turn_max: float = DEFAULT_TURN_MAX
    hold_times: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HOLD_TIMES))
    baseline_ear: float | None = None
    neutral_turn: float | None = None
    calibrated: bool = False
    sample_count: int = 0

    @classmethod
    def defaults(cls, sample_count: int = 0) -> "Thresholds":
        """Return default fallback thresholds."""
        return cls(calibrated=False, sample_count=sample_count)
