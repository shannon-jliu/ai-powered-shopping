"""
Camera Abstraction Module
Handles real-time video capture from GoPro Hero 8 (via GoPro Webcam virtual device),
built-in FaceTime HD camera using macOS AVFoundation, or offline video replay.
"""

import os
from typing import Any, Optional, Tuple
import cv2


class FreshFrameGrabber:
    """
    Direct, low-latency camera or video-file stream wrapper.
    Uses synchronous macOS AVFoundation reads for live cameras to avoid multi-threaded
    CoreMediaIO/Metal SIGSEGV crashes on Apple Silicon.
    """

    def __init__(
        self,
        device_index: int = 0,
        width: int = 1920,
        height: int = 1080,
        video_path: Optional[str] = None,
    ):
        self.device_index = device_index
        self.video_path = video_path
        self.is_file = video_path is not None
        self.target_width = width
        self.target_height = height

        if self.is_file:
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"Video file not found: {video_path}")
            print(f"[Camera] Opening offline video file: {video_path}")
            self.cap = cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                raise RuntimeError(f"Failed to open video file: {video_path}")
        else:
            print(f"[Camera] Opening video device index {device_index} (AVFoundation)...")
            self.cap = cv2.VideoCapture(device_index, cv2.CAP_AVFOUNDATION)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"Failed to open camera device index {device_index}. "
                    "Ensure the GoPro Webcam app is running or camera permissions are granted."
                )

            # Configure target resolution & minimal buffer size for live capture
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Warmup capture session
            for _ in range(3):
                self.cap.read()

        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.source_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.is_file else -1
        print(
            f"[Camera] Connected! Resolution: {self.actual_width}x{self.actual_height} "
            f"@ {self.source_fps:.1f} FPS"
        )

    def read(self) -> Tuple[bool, Optional[Any]]:
        """Reads the next frame from the live camera or offline video stream."""
        if not self.cap.isOpened():
            return False, None
        ok, frame = self.cap.read()
        if (
            ok
            and frame is not None
            and not self.is_file
            and self.target_width > 0
            and self.target_height > 0
        ):
            h, w = frame.shape[:2]
            if w == self.target_width * 2 and h == self.target_height * 2:
                frame = frame[::2, ::2].copy()
            elif w > self.target_width or h > self.target_height:
                frame = cv2.resize(
                    frame,
                    (self.target_width, self.target_height),
                    interpolation=cv2.INTER_LINEAR,
                )
        return ok, frame

    def release(self):
        """Releases the camera hardware."""
        print("[Camera] Releasing video device...")
        if self.cap.isOpened():
            self.cap.release()
        print("[Camera] Device released.")


def list_available_cameras(max_devices: int = 4):
    """Utility to test and print available camera indices."""
    print("=== Scanning Camera Devices ===")
    available = []
    for i in range(max_devices):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            # Virtual cameras (such as GoPro Webcam) can take 2-4 reads to deliver a frame
            frame = None
            ret = False
            for _ in range(4):
                ret, frame = cap.read()
                if ret and frame is not None:
                    break
            if ret and frame is not None:
                h, w = frame.shape[:2]
                print(f" -> Device {i}: ACTIVE ({w}x{h})")
                available.append(i)
            cap.release()
    return available


if __name__ == "__main__":
    cams = list_available_cameras()
    if cams:
        print(f"Active cameras: {cams}")
        grabber = FreshFrameGrabber(device_index=cams[0])
        ret, frame = grabber.read()
        if ret:
            print(f"Successfully grabbed test frame: {frame.shape}")
        grabber.release()
    else:
        print("No active cameras found.")

