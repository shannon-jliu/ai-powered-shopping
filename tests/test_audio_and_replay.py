"""
Unit tests for AudioNotifier and offline video file replay.
"""

import os
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from src.audio import AudioNotifier
from src.camera import FreshFrameGrabber


class TestAudioNotifier(unittest.TestCase):

    def test_speech_and_cooldown(self):
        calls = []
        audio = AudioNotifier(mode="speech", cooldown_sec=5.0, runner=lambda cmd: calls.append(cmd))

        # First spotted alert triggers chime + spoken cue
        triggered = audio.alert_spotted("red onion", allergens=["dairy"], now=100.0)
        self.assertTrue(triggered)
        self.assertEqual(calls[0][0], "afplay")
        self.assertEqual(calls[1][0], "say")
        self.assertIn("Spotted red onion", calls[1][-1])
        self.assertIn("dairy", calls[1][-1])

        # Second call inside cooldown is suppressed
        self.assertFalse(audio.alert_spotted("red onion", now=102.0))

        # Call after cooldown fires again
        self.assertTrue(audio.alert_spotted("red onion", now=106.0))

    def test_chime_and_mute_modes(self):
        chime_calls = []
        chime_audio = AudioNotifier(mode="chime", runner=lambda cmd: chime_calls.append(cmd))
        chime_audio.confirm_cart(["garlic"], remaining=2)
        self.assertEqual(len(chime_calls), 1)
        self.assertEqual(chime_calls[0][0], "afplay")

        mute_calls = []
        mute_audio = AudioNotifier(mode="mute", runner=lambda cmd: mute_calls.append(cmd))
        self.assertFalse(mute_audio.alert_spotted("garlic", now=10.0))
        self.assertFalse(mute_audio.confirm_cart(["garlic"], remaining=0))
        self.assertEqual(mute_calls, [])


class TestVideoReplayGrabber(unittest.TestCase):

    def test_video_file_replay_reads_all_frames(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "sample.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(video_path, fourcc, 10.0, (160, 120))
            for idx in range(4):
                frame = np.full((120, 160, 3), idx * 40, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            grabber = FreshFrameGrabber(video_path=video_path)
            self.assertTrue(grabber.is_file)
            frames = []
            while True:
                ret, frame = grabber.read()
                if not ret:
                    break
                frames.append(frame)
            grabber.release()

            self.assertEqual(len(frames), 4)
            self.assertEqual(frames[0].shape, (120, 160, 3))

    def test_live_camera_downscales_oversized_frames(self):
        class DummyCap:
            def isOpened(self):
                return True

            def set(self, *_args):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 1920
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 1080
                return 30.0

            def read(self):
                return True, np.zeros((1080, 1920, 3), dtype=np.uint8)

            def release(self):
                pass

        with patch("src.camera.cv2.VideoCapture", return_value=DummyCap()):
            grabber = FreshFrameGrabber(device_index=1, width=960, height=540)
            ok, frame = grabber.read()
            grabber.release()

        self.assertTrue(ok)
        self.assertEqual(frame.shape, (540, 960, 3))
        self.assertTrue(frame.flags["C_CONTIGUOUS"])


if __name__ == "__main__":
    unittest.main()
