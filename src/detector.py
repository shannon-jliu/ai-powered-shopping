"""
YOLO-World Open-Vocabulary Detector Module
Wraps Ultralytics YOLO-World v2 to enable real-time detection of arbitrary
recipe ingredients using pre-computed CLIP text embeddings on Apple Silicon MPS.
"""

from typing import List, Dict, Tuple, Optional
import cv2
import torch
from ultralytics import YOLO
import numpy as np


DEFAULT_DISTRACTORS = [
    "peanut butter jar",
    "creamy peanut butter",
    "tan plastic jar",
    "brown jar",
    "jam jar",
    "mayonnaise jar",
    "pickle jar",
    "honey bottle",
    "water bottle",
    "coffee mug",
    "soda can",
    "cereal box",
    "chip bag",
    "human hand",
]


def is_tan_non_tomato_jar(frame: np.ndarray, box: Tuple[int, int, int, int]) -> bool:
    """
    Rejects tan/brown jars (e.g., red-lidded peanut butter jars) that visually
    mimic tomato/marinara sauce jars when held sideways or under glare.
    """
    if frame is None or frame.size == 0:
        return False
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if (x2 - x1) < 20 or (y2 - y1) < 20:
        return False

    # Inspect the lower ~72% body below any red cap/lid
    body_y1 = y1 + int((y2 - y1) * 0.28)
    body = frame[body_y1:y2, x1:x2]
    if body.size == 0:
        return False

    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    ch, cs, cv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red_pct = float(np.mean(((ch <= 8) | (ch >= 168)) & (cs >= 80) & (cv >= 40)) * 100.0)
    tan_pct = float(np.mean((ch >= 10) & (ch <= 24) & (cs >= 55) & (cv >= 55)) * 100.0)
    return (tan_pct >= 25.0) and (tan_pct > red_pct * 1.4)


class YOLOWorldDetector:
    """
    Open-vocabulary object detector using YOLO-World v2.
    Pre-computes and caches text embeddings for target ingredients once,
    enabling high-throughput visual detection on live video frames.
    """

    def __init__(
        self,
        model_name: str = "yolov8s-worldv2.pt",
        device: Optional[str] = None,
        conf_threshold: float = 0.25,
        imgsz: int = 640
    ):
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

        # Auto-detect Apple Silicon MPS or fall back to CPU
        if device is None:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device

        print(f"[Detector] Loading {model_name} on device '{self.device}'...")
        self.model = YOLO(model_name)

        # Pre-fuse Conv+BatchNorm on CPU to prevent PyTorch MPS fusion crash on Apple Silicon
        try:
            self.model.fuse()
        except Exception:
            pass

        self.current_classes: List[str] = []
        self._distractor_set = set()

    def set_classes(self, target_ingredients: List[str], use_distractors: bool = True):
        """
        Encodes target ingredient names (plus non-overlapping hard-negative distractors)
        into offline text embeddings and assigns them as fixed weights in the detection head.
        """
        if not target_ingredients:
            print("[Detector] Warning: No target ingredients provided.")
            return

        cleaned = [item.strip() for item in target_ingredients if item.strip()]
        target_lowers = [c.lower() for c in cleaned]
        distractors = []
        if use_distractors:
            container_words = {"jar", "bottle", "can", "box", "bag", "mug", "cup", "of"}
            for d in DEFAULT_DISTRACTORS:
                d_tokens = [tok for tok in d.lower().split() if tok not in container_words]
                if not any(tok in t for t in target_lowers for tok in d_tokens):
                    distractors.append(d)

        combined = list(dict.fromkeys(cleaned + distractors))
        self.current_classes = combined
        self._distractor_set = set(distractors)
        print(
            f"[Detector] Setting {len(cleaned)} target classes "
            f"(+{len(distractors)} negative distractors): {cleaned}"
        )
        self.model.set_classes(combined)

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Runs object detection on a single video frame.
        Returns a list of detected objects:
            [{"name": str, "confidence": float, "box": (x1, y1, x2, y2)}]
        """
        if frame is None or len(self.current_classes) == 0:
            return []

        # Predict with letterboxing to self.imgsz and class-agnostic NMS to suppress duplicate alias boxes
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            device=self.device,
            conf=self.conf_threshold,
            iou=0.5,
            agnostic_nms=True,
            verbose=False
        )

        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                # Resolve class name
                if cls_id in self.model.names:
                    class_name = self.model.names[cls_id]
                elif cls_id < len(self.current_classes):
                    class_name = self.current_classes[cls_id]
                else:
                    class_name = f"item_{cls_id}"

                if class_name in self._distractor_set:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                lower_name = class_name.lower()
                if (
                    ("tomato" in lower_name or "marinara" in lower_name)
                    and ("jar" in lower_name or "sauce" in lower_name)
                    and is_tan_non_tomato_jar(frame, (x1, y1, x2, y2))
                ):
                    continue

                detections.append({
                    "name": class_name,
                    "confidence": conf,
                    "box": (x1, y1, x2, y2)
                })

        return detections


if __name__ == "__main__":
    print("Testing YOLOWorldDetector initialization...")
    detector = YOLOWorldDetector()
    detector.set_classes(["apple", "banana", "bottle"])
    # Dummy frame test
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    res = detector.detect(dummy)
    print(f"Detection test completed on dummy frame: {len(res)} detections.")

