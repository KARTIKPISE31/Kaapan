"""Central configuration and default thresholds for ResQ."""
from dataclasses import dataclass, field


APP_NAME = "ResQ"
APP_TAGLINE = "Detect. Alert. Protect."
WINDOW_TITLE = f"{APP_NAME} - {APP_TAGLINE}"

# MediaPipe Face Mesh landmark indices
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
LEFT_EYE_OUTER_IDX = 33
LEFT_EYE_INNER_IDX = 133
RIGHT_EYE_INNER_IDX = 362
RIGHT_EYE_OUTER_IDX = 263
MOUTH_TOP_IDX = 13
MOUTH_BOTTOM_IDX = 14
MOUTH_LEFT_IDX = 61
MOUTH_RIGHT_IDX = 291
NOSE_TIP_IDX = 1
CHIN_IDX = 152
LEFT_CHEEK_IDX = 234
RIGHT_CHEEK_IDX = 454

# Default fallback thresholds (used if calibration is skipped or has too few samples)
DEFAULT_EAR_MIN = 0.21
DEFAULT_MAR_MAX = 0.60
DEFAULT_TURN_MIN = 0.30
DEFAULT_TURN_MAX = 0.70

DEFAULT_HEAD_DOWN_BASELINE = 0.35
DEFAULT_HEAD_DOWN_MARGIN = 0.08
DEFAULT_HEAD_DOWN_HOLD_SEC = 1.5
DEFAULT_HEAD_DOWN_SMOOTH_WINDOW = 5
CALIBRATION_HEAD_DOWN_RANGE = (0.10, 0.75)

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

# Phone detection parameters
DEFAULT_PHONE_MODEL_PATH = "models/efficientdet_lite0.tflite"
DEFAULT_PHONE_SCORE_THRESHOLD = 0.35
DEFAULT_PHONE_INTERVAL = 4
PHONE_CONFIRM_SEC = 1.0
PHONE_WINDOW_SEC = 1.3
PHONE_MIN_RATIO = 0.60
PHONE_MIN_CHECKS = 3
PHONE_CLEAR_CONSECUTIVE = 2
PHONE_CLEAR_TIMEOUT_SEC = 0.6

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
    head_down_baseline: float = DEFAULT_HEAD_DOWN_BASELINE
    head_down_margin: float = DEFAULT_HEAD_DOWN_MARGIN
    head_down_max: float = DEFAULT_HEAD_DOWN_BASELINE + DEFAULT_HEAD_DOWN_MARGIN
    hold_times: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HOLD_TIMES))
    baseline_ear: float | None = None
    neutral_turn: float | None = None
    calibrated: bool = False
    sample_count: int = 0

    @classmethod
    def defaults(
        cls,
        sample_count: int = 0,
        head_down_margin: float = DEFAULT_HEAD_DOWN_MARGIN,
    ) -> "Thresholds":
        """Return default fallback thresholds."""
        margin = max(0.01, float(head_down_margin))
        return cls(
            head_down_baseline=DEFAULT_HEAD_DOWN_BASELINE,
            head_down_margin=margin,
            head_down_max=DEFAULT_HEAD_DOWN_BASELINE + margin,
            calibrated=False,
            sample_count=sample_count,
        )
