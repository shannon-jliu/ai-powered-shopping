"""
Packaging Text Classification (OCR) Module
Reads printed labels on grocery boxes, bags, cans, and jars asynchronously
so packaged items (e.g., shredded mozzarella cheese) are recognized by text
even when the outer packaging lacks distinctive produce visuals.
"""

from difflib import SequenceMatcher
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


_GENERIC_WORDS = {
    "fresh", "whole", "chopped", "diced", "sliced", "shredded", "minced",
    "canned", "crushed", "jar", "can", "box", "bag", "bottle", "bunch",
    "head", "cloves", "leaves", "cheese", "sauce", "pasta", "dry", "ground",
    "red", "green", "yellow", "white", "black", "purple", "natural", "organic",
    "low", "fat", "free", "style", "brand", "with", "and", "of", "in", "the",
}


def _find_tesseract() -> Optional[str]:
    for candidate in (shutil.which("tesseract"), "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"):
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def _preprocess_for_ocr(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    """Downscales and enhances contrast on a frame ROI for legible label OCR."""
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def match_text_to_targets(
    ocr_text: str,
    target_items: Sequence[Tuple[str, List[str]]],
    fuzzy_threshold: float = 0.86,
) -> List[str]:
    """
    Matches recognized packaging text against target ingredient names & aliases.
    `target_items` is a sequence of (canonical_name, aliases).
    Returns matched canonical ingredient names.
    """
    normalized = re.sub(r"[^a-z0-9\s]", " ", ocr_text.lower())
    normalized = " ".join(normalized.split())
    if len(normalized) < 3:
        return []

    words = normalized.split()
    matched: List[str] = []

    for canon_name, aliases in target_items:
        phrases = [canon_name.lower().strip()] + [a.lower().strip() for a in aliases]
        # Avoid matching a pasta/spaghetti target against a jar of pasta/spaghetti sauce
        allows_sauce = any("sauce" in p for p in phrases)
        target_text = normalized if allows_sauce else re.sub(
            r"\b(?:spaghetti|pasta)\s+sauce\b|\bsauce\s+(?:for|with)\s+(?:spaghetti|pasta)\b",
            " ",
            normalized,
        )
        target_text = " ".join(target_text.split())
        if len(target_text) < 3:
            continue
        target_words = target_text.split()
        hit = False

        for phrase in phrases:
            p_clean = " ".join(re.sub(r"[^a-z0-9\s]", " ", phrase).split())
            if not p_clean:
                continue

            # 1. Exact full-phrase match inside OCR text (highest precision)
            if re.search(rf"\b{re.escape(p_clean)}\b", target_text):
                hit = True
                break

            # 2. Distinctive keyword tokens only; never fall back to single generic words like "pasta"
            sig_tokens = [t for t in p_clean.split() if t not in _GENERIC_WORDS and len(t) >= 4]

            # Require all distinctive tokens if multi-word distinctive phrase (e.g. "mozzarella", "spaghetti", "tomatoes")
            if sig_tokens and all(
                any(
                    tok == w or (len(tok) >= 6 and len(w) >= 5 and SequenceMatcher(None, tok, w).ratio() >= fuzzy_threshold)
                    for w in target_words
                )
                for tok in sig_tokens
            ):
                hit = True
                break

        if hit:
            matched.append(canon_name)

    return matched


_CONTRADICTING_LABELS = {
    "peanut", "peanuts", "butter", "creamy", "crunchy", "spread",
    "jif", "skippy", "peter", "teddie", "smuckers", "nutella",
    "almond", "cashew", "hazelnut", "nut",
    "mayonnaise", "mayo", "mustard", "ketchup", "honey", "jam", "jelly",
    "pickles", "salsa", "coffee", "tea", "yogurt", "oatmeal", "cereal", "soda",
}


def find_contradicting_words(ocr_text: str, target_names: Sequence[str]) -> List[str]:
    """
    Returns non-target retail product words seen in OCR text (e.g., 'peanut', 'butter')
    so visually similar containers like a peanut butter jar do not trigger false alerts.
    """
    normalized = " ".join(re.sub(r"[^a-z0-9\s]", " ", ocr_text.lower()).split())
    if not normalized:
        return []
    ocr_words = set(normalized.split())
    target_tokens = {
        tok
        for name in target_names
        for tok in re.sub(r"[^a-z0-9\s]", " ", name.lower()).split()
    }
    return sorted((_CONTRADICTING_LABELS - target_tokens) & ocr_words)


class PackagingOCRClassifier:
    """
    Runs non-blocking background OCR over video frames at a capped cadence so
    the main YOLO-World vision loop maintains full frame rate.
    """

    def __init__(
        self,
        target_items: Sequence[Tuple[str, List[str]]],
        interval_sec: float = 0.35,
        text_ttl_sec: float = 1.2,
        runner: Optional[Callable[[bytes], str]] = None,
    ):
        self.target_items = list(target_items)
        self.interval_sec = interval_sec
        self.text_ttl_sec = text_ttl_sec
        self._runner = runner
        self._tesseract_bin = None if runner is not None else _find_tesseract()
        self.enabled = (self._runner is not None) or (self._tesseract_bin is not None)

        self._lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None
        self._latest_matches: List[str] = []
        self._latest_text: str = ""
        self._latest_text_at: float = 0.0
        self._last_submitted_at: float = 0.0
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        if self.enabled:
            self._worker = threading.Thread(target=self._run_loop, daemon=True)
            self._worker.start()

    def _run_ocr_sync(self, frame: np.ndarray) -> str:
        gray = _preprocess_for_ocr(frame)
        ok, buf = cv2.imencode(".png", gray)
        if not ok:
            return ""
        if self._runner is not None:
            return self._runner(buf.tobytes())
        env = dict(os.environ)
        env["OMP_THREAD_LIMIT"] = "1"
        try:
            res = subprocess.run(
                [self._tesseract_bin, "stdin", "stdout", "--psm", "11"],
                input=buf.tobytes(),
                env=env,
                capture_output=True,
                timeout=2.0,
            )
            return res.stdout.decode("utf-8", errors="ignore")
        except Exception:
            return ""

    def _run_loop(self):
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.2)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None

            if frame is None:
                continue

            text = self._run_ocr_sync(frame)
            cleaned_text = " ".join(text.split())
            matches = match_text_to_targets(text, self.target_items)
            now = time.time()
            with self._lock:
                # Retain the last readable label briefly so 1 blurry glare frame
                # does not immediately un-suppress a contradicting package label.
                if cleaned_text or (now - self._latest_text_at) > self.text_ttl_sec:
                    self._latest_text = cleaned_text
                    self._latest_matches = matches
                    if cleaned_text:
                        self._latest_text_at = now

    def submit_and_poll(self, frame: np.ndarray) -> Tuple[List[str], str]:
        """
        Submits a frame copy if the OCR worker is due and returns the latest
        non-blocking (matched_ingredient_names, raw_ocr_snippet).
        """
        if not self.enabled or frame is None:
            return [], ""

        now = time.time()
        if (now - self._last_submitted_at) >= self.interval_sec:
            with self._lock:
                if self._pending_frame is None:
                    self._pending_frame = frame.copy()
                    self._last_submitted_at = now
                    self._wake_event.set()

        with self._lock:
            return list(self._latest_matches), self._latest_text

    def close(self):
        self._stop_event.set()
        self._wake_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)
