"""Non-blocking audio alerts so video capture and display never freeze."""
import sys
import threading
import time

from core.config import (
    ALERT_BEEP_COOLDOWN_SEC,
    ALERT_BEEP_DURATION_MS,
    ALERT_BEEP_FREQ_HZ,
)


def _play_beep(freq_hz: int, duration_ms: int) -> None:
    """Emit a single audible beep synchronously inside the worker thread."""
    try:
        if sys.platform == "win32":
            import winsound

            winsound.Beep(freq_hz, duration_ms)
        else:
            print("\a", end="", flush=True)
    except Exception:
        # Audio hardware may be missing on headless machines; never crash the alert thread.
        pass


class NonBlockingBeep:
    """Plays alert beeps on a background worker thread with cooldown rate-limiting."""

    def __init__(
        self,
        enabled: bool = True,
        freq_hz: int = ALERT_BEEP_FREQ_HZ,
        duration_ms: int = ALERT_BEEP_DURATION_MS,
        cooldown_sec: float = ALERT_BEEP_COOLDOWN_SEC,
    ) -> None:
        self.enabled = enabled
        self.freq_hz = freq_hz
        self.duration_ms = duration_ms
        self.cooldown_sec = max(0.0, float(cooldown_sec))

        self._trigger_event = threading.Event()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._last_trigger_time = 0.0
        self._thread: threading.Thread | None = None

        if self.enabled:
            self._thread = threading.Thread(
                target=self._worker,
                name="resq-audio-alert",
                daemon=True,
            )
            self._thread.start()

    def trigger(self, now: float | None = None) -> bool:
        """Request a beep without blocking. Returns True if a new beep was scheduled."""
        if not self.enabled or self._stop_event.is_set():
            return False

        current = time.monotonic() if now is None else now
        with self._lock:
            if (current - self._last_trigger_time) < self.cooldown_sec:
                return False
            self._last_trigger_time = current
            self._trigger_event.set()
            return True

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            fired = self._trigger_event.wait(timeout=0.2)
            if not fired:
                continue
            self._trigger_event.clear()
            if self._stop_event.is_set():
                break
            _play_beep(self.freq_hz, self.duration_ms)

    def close(self) -> None:
        """Stop the background audio thread cleanly."""
        self._stop_event.set()
        self._trigger_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def __enter__(self) -> "NonBlockingBeep":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
