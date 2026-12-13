"""
Audio Feedback Module
Provides non-blocking auditory chimes and spoken notifications for hands-free
grocery shopping via macOS audio output / Bluetooth earbuds.
"""

import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional


class AudioNotifier:
    """
    Delivers rate-limited spoken cues and system sound chimes without blocking
    the real-time computer vision loop.
    """

    SPOTTED_SOUND = "/System/Library/Sounds/Tink.aiff"
    CART_SOUND = "/System/Library/Sounds/Ping.aiff"

    def __init__(
        self,
        mode: str = "speech",
        cooldown_sec: float = 6.0,
        speech_rate: int = 195,
        runner: Optional[Callable[[List[str]], object]] = None,
    ):
        if mode not in ("speech", "chime", "mute"):
            raise ValueError(f"Unsupported audio mode: {mode}")
        self.mode = mode
        self.cooldown_sec = cooldown_sec
        self.speech_rate = speech_rate
        self._runner = runner
        self._last_announced: Dict[str, float] = {}
        self._speech_proc = None

    def _spawn(self, cmd: List[str]):
        """Runs an audio command asynchronously when on macOS or via injected runner."""
        if self._runner is not None:
            return self._runner(cmd)
        if sys.platform != "darwin":
            return None
        try:
            return subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None

    def _play_chime(self, sound_path: str):
        if self.mode == "mute":
            return
        self._spawn(["afplay", sound_path])

    def speak(self, text: str):
        """Speaks text asynchronously if speech mode is active and no speech is playing."""
        if self.mode != "speech" or not text.strip():
            return
        if self._speech_proc is not None and hasattr(self._speech_proc, "poll"):
            if self._speech_proc.poll() is None:
                return
        self._speech_proc = self._spawn(["say", "-r", str(self.speech_rate), text])

    def alert_spotted(
        self,
        item_name: str,
        allergens: Optional[List[str]] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Notifies shopper when a target ingredient enters view on a shelf."""
        if self.mode == "mute":
            return False

        ts = time.time() if now is None else now
        key = item_name.lower().strip()
        last = self._last_announced.get(key)
        if last is not None and (ts - last) < self.cooldown_sec:
            return False

        self._last_announced[key] = ts
        self._play_chime(self.SPOTTED_SOUND)

        if self.mode == "speech":
            message = f"Spotted {item_name}"
            if allergens:
                message += f", allergen alert: {', '.join(allergens)}"
            self.speak(message)
        return True

    def confirm_cart(self, item_names: List[str], remaining: int) -> bool:
        """Confirms items added to cart and announces remaining checklist count."""
        if self.mode == "mute" or not item_names:
            return False

        self._play_chime(self.CART_SOUND)
        if self.mode == "speech":
            joined = ", ".join(item_names)
            if remaining == 0:
                self.speak(f"Added {joined}. All items collected.")
            else:
                noun = "item" if remaining == 1 else "items"
                self.speak(f"Added {joined}, {remaining} {noun} remaining")
        return True
