"""
User Interface and HUD Overlay Module
Renders bounding boxes, target labels, and a semi-transparent
interactive shopping checklist directly onto the OpenCV video frame.
"""

import cv2
import numpy as np
from typing import List, Dict
from src.tracker import ChecklistTracker, ChecklistItem


def _draw_translucent_panel(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.78):
    """Blends a semi-transparent dark panel over a clamped frame ROI without copying the full frame."""
    h, w = frame.shape[:2]
    rx1, ry1 = max(0, x1), max(0, y1)
    rx2, ry2 = min(w, x2), min(h, y2)
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = frame[ry1:ry2, rx1:rx2]
    dark = np.full_like(roi, (25, 25, 25))
    cv2.addWeighted(dark, alpha, roi, 1.0 - alpha, 0, dst=roi)
    cv2.rectangle(frame, (rx1, ry1), (rx2 - 1, ry2 - 1), (80, 80, 80), 1)


def draw_hud(
    frame: np.ndarray,
    detections: List[Dict],
    tracker: ChecklistTracker,
    fps: float,
    confirmation_threshold: int = 5,
    skip_mode: bool = False,
) -> np.ndarray:
    """
    Renders bounding boxes and an on-screen shopping checklist HUD over the frame.
    """
    h, w = frame.shape[:2]
    items = tracker.get_items()
    summary = tracker.get_summary()

    # 1. Draw Bounding Boxes for detected objects
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        name = det["name"].lower()
        conf = det["confidence"]

        # Check status from tracker
        is_in_cart = False
        is_skipped = False
        is_spotted = False
        consecutive = 0
        for item in items:
            if item.name in name or name in item.name or any(a in name or name in a for a in getattr(item, "aliases", [])):
                is_in_cart = item.found
                is_skipped = getattr(item, "skipped", False)
                is_spotted = item.in_view
                consecutive = item.consecutive_frames
                break

        if is_in_cart:
            box_color = (0, 230, 0)       # Bright Green
            status_tag = "[IN CART]"
        elif is_skipped:
            box_color = (130, 130, 130)   # Muted Gray
            status_tag = "[DON'T NEED]"
        elif is_spotted:
            box_color = (0, 215, 255)     # Glowing Gold
            status_tag = "[SPOTTED]"
        else:
            box_color = (255, 220, 50)    # Tentative Cyan
            status_tag = f"[{consecutive}/{confirmation_threshold}]"

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        # Label pill
        label = f"{det['name']} {status_tag} {conf:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        
        y_text = max(y1 - 6, th + 6)
        x_pill = max(0, min(x1, w - tw - 8))
        cv2.rectangle(frame, (x_pill, y_text - th - 4), (x_pill + tw + 6, y_text + 4), box_color, -1)
        cv2.putText(frame, label, (x_pill + 3, y_text - 2), font, font_scale, (0, 0, 0), thickness)

    # 2. Draw Semi-Transparent Sidebar for Checklist HUD
    scale = max(0.65, min(1.0, w / 1920.0))
    sidebar_w = min(w - 30, int(720 * scale))
    row_h = int(46 * scale)
    header_h = int(120 * scale)
    sidebar_h = min(h - int(130 * scale), header_h + row_h * len(items) + 12)
    _draw_translucent_panel(frame, 15, 15, 15 + sidebar_w, 15 + sidebar_h, alpha=0.80)

    # Title & Stats
    cv2.putText(frame, "AI GROCERY ASSISTANT", (32, int(52 * scale) + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.90 * scale, (0, 235, 255), 2)

    skipped_count = summary.get("skipped", 0)
    progress_text = (
        f"In Cart: {summary['found']}/{summary['total']}  |  "
        f"Need: {summary['remaining']}  |  Skip: {skipped_count}"
    )
    cv2.putText(frame, progress_text, (32, int(88 * scale) + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68 * scale, (235, 235, 235), 2)

    # Checklist Items with Keyboard Shortcut Numbers (1-9)
    y_cursor = header_h + 10
    text_x = 32 + int(105 * scale)
    for idx, item in enumerate(items, 1):
        if item.found:
            box_sym = f"[{idx}] [X]"
            sym_color = (0, 255, 0)         # Green
            text_color = (180, 255, 180)
            status_suffix = " (In Cart)"
        elif getattr(item, "skipped", False):
            box_sym = f"[{idx}] [-]"
            sym_color = (140, 140, 140)     # Muted Gray
            text_color = (155, 155, 155)
            status_suffix = " (Don't Need)"
        elif item.in_view:
            box_sym = f"[{idx}] [!]"
            sym_color = (0, 215, 255)       # Gold
            text_color = (100, 235, 255)
            status_suffix = " [SPOTTED]"
        else:
            box_sym = f"[{idx}] [ ]"
            sym_color = (180, 180, 180)
            text_color = (240, 240, 240)
            status_suffix = ""

        qty_prefix = f"{item.quantity} " if getattr(item, "quantity", None) else ""
        allergen_list = getattr(item, "allergens", []) or []
        allergen_tag = f" [!{','.join(allergen_list)}]" if allergen_list else ""
        if allergen_list and not item.found and not getattr(item, "skipped", False):
            text_color = (80, 175, 255)     # Warm orange warning in BGR

        display_name = f"{qty_prefix}{item.name}"[:24]
        cv2.putText(frame, box_sym, (32, y_cursor),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72 * scale, sym_color, 2)
        cv2.putText(frame, f"{display_name}{allergen_tag}{status_suffix}", (text_x, y_cursor),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72 * scale, text_color, 2)
        y_cursor += row_h

    # 3. Top-Right Telemetry & FPS Pill
    telemetry_w = int(265 * scale)
    telemetry_h = int(52 * scale)
    tx = w - telemetry_w - 15
    ty = 15
    _draw_translucent_panel(frame, tx, ty, tx + telemetry_w, ty + telemetry_h, alpha=0.80)

    fps_color = (0, 255, 0) if fps >= 20.0 else (0, 180, 255)
    cv2.putText(frame, f"FPS: {fps:.1f} (M3 MPS)", (tx + 16, ty + int(34 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72 * scale, fps_color, 2)

    # 4. Top Shelf Alert Banner (positioned cleanly between sidebar and FPS pill)
    spotted_items = [
        item for item in items
        if item.in_view and not item.found and not getattr(item, "skipped", False)
    ]
    if spotted_items:
        banner_text = f"SPOTTED: {spotted_items[0].name.upper()}!  [SPACE] Add  |  [d] Don't Need"
        b_scale = 0.78 * scale
        (bw, bh), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, b_scale, 2)
        min_x = 15 + sidebar_w + 24
        max_x = tx - bw - 24
        if max_x >= min_x:
            bx = min(max_x, max(min_x, (w - bw) // 2))
            by = int(46 * scale)
        else:
            bx = max(25, (w - bw) // 2)
            by = 15 + sidebar_h + int(42 * scale)
        cv2.rectangle(frame, (bx - 16, by - bh - 10), (bx + bw + 16, by + 10), (0, 180, 255), -1)
        cv2.rectangle(frame, (bx - 16, by - bh - 10), (bx + bw + 16, by + 10), (255, 255, 255), 2)
        cv2.putText(frame, banner_text, (bx, by - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, b_scale, (0, 0, 0), 2)

    # 5. Interactive Controls Panel (2 legible rows at bottom)
    footer_h = int(92 * scale)
    fy1 = h - footer_h - 14
    fy2 = h - 14
    _draw_translucent_panel(frame, 15, fy1, w - 15, fy2, alpha=0.84)

    if skip_mode:
        msg = "DON'T NEED MODE: Press [1-9] to mark/unmark item  (any other key cancels)"
        cv2.putText(frame, msg, (34, fy1 + int(56 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.84 * scale, (0, 215, 255), 2)
    else:
        line1 = "[SPACE] Add Spotted to Cart   |   [1-9] Toggle In Cart   |   [q] Quit"
        line2 = "[x] then [1-9] Mark Don't Need   |   [d] Skip Spotted Item"
        cv2.putText(frame, line1, (34, fy1 + int(36 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.76 * scale, (255, 255, 255), 2)
        cv2.putText(frame, line2, (34, fy1 + int(74 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.74 * scale, (0, 240, 255), 2)

    return frame

