"""
Alert Module for the Animal Detection System.

This module provides the AlertManager class, which handles audio
notifications when an animal is detected. Alerts are played in
background threads to avoid blocking the video processing loop.

Classes:
    AlertManager: Threaded audio alert controller with cooldown logic.

Note:
    This module uses ``winsound.Beep`` which is Windows-only.
    For cross-platform support, consider replacing with ``playsound``
    or ``pygame.mixer``.
"""
import threading
import winsound
import time
from .config import ALERT_SOUND_FREQ, ALERT_SOUND_DURATION

class AlertManager:
    """
    Manages non-blocking audio alerts for the detection system.

    Uses a cooldown mechanism to prevent alert fatigue. After an alert
    is triggered, subsequent alerts are suppressed for a configurable
    duration (default: 2 seconds).

    Attributes:
        _last_alert_time (float): Timestamp of the last triggered alert.
        _alert_cooldown (float): Minimum seconds between consecutive alerts.
    """

    def __init__(self):
        """Initialize the AlertManager with default cooldown settings."""
        self._last_alert_time = 0
        self._alert_cooldown = 2.0 # Wait 2 seconds between audio double-beeps
        
    def _play_beep_sync(self):
        """Play a double-beep alert sound synchronously (internal use only).

        This method is intended to be called in a background thread.
        It plays two quick beeps at the frequency and duration specified
        in the configuration module.
        """
        try:
            # Play two quick pulses for urgency
            winsound.Beep(ALERT_SOUND_FREQ, ALERT_SOUND_DURATION)
            time.sleep(0.1)
            winsound.Beep(ALERT_SOUND_FREQ, ALERT_SOUND_DURATION)
        except Exception as e:
            print(f"Audio Alert Warning: {e}")

    def trigger_audio_alert(self):
        """Trigger a non-blocking audio alert if cooldown period has elapsed.

        Spawns a daemon thread to play the beep sound so that the main
        video processing loop is not blocked.

        Returns:
            bool: True if the alert was triggered, False if still in cooldown.
        """
        current_time = time.time()
        if current_time - self._last_alert_time >= self._alert_cooldown:
            self._last_alert_time = current_time
            # Start thread to play sound without pausing the video
            threading.Thread(target=self._play_beep_sync, daemon=True).start()
            return True
        return False
