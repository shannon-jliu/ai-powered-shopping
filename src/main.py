"""
AI-Powered Grocery Shopping Assistant
- Recipe NLP extraction (scaling, allergens, semantic canonicalization)
- Open-vocabulary YOLO-World detection on Apple Silicon MPS
- GoPro Hero 8 real-time video capture via AVFoundation or offline video replay
- Temporal voting checklist state tracking
- Live OpenCV HUD display, spoken audio cues, and event telemetry logging
"""

import argparse
import json
import os
import sys
import time
import cv2
import torch  # Initialize PyTorch before recipe_parser/pycrfsuite on macOS

from src.audio import AudioNotifier
from src.camera import FreshFrameGrabber, list_available_cameras
from src.recipe_parser import parse_recipe_text, load_recipe_file
from src.detector import YOLOWorldDetector
from src.ocr import PackagingOCRClassifier, find_contradicting_words
from src.tracker import ChecklistTracker
from src.ui import draw_hud


DEFAULT_RECIPE = """
1 can crushed tomatoes
1 red onion
1 head garlic
1 bunch fresh basil
1 cup mozzarella cheese
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI-Powered Grocery Shopping Assistant (CS 4701 MVP)"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0 for GoPro Hero 8, 1 for FaceTime HD)"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Optional path to a recorded video file for reproducible offline replay"
    )
    parser.add_argument(
        "--recipe",
        type=str,
        default=None,
        help="Path to recipe text file (default: built-in sample recipe)"
    )
    parser.add_argument(
        "--servings",
        type=float,
        default=1.0,
        help="Portion scale multiplier applied to ingredient quantities (default: 1.0)"
    )
    parser.add_argument(
        "--allergens",
        type=str,
        default="",
        help="Comma-separated allergens to flag (e.g., 'dairy,gluten,nuts')"
    )
    parser.add_argument(
        "--exclude-allergens",
        action="store_true",
        help="Omit ingredients matching --allergens instead of flagging them"
    )
    parser.add_argument(
        "--skip",
        type=str,
        default="",
        help="Comma-separated items you already have / don't need (e.g., 'garlic,basil')"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8s-worldv2.pt",
        help="YOLO-World model variant (default: yolov8s-worldv2.pt)"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.12,
        help="Confidence threshold for object detection (default: 0.12)"
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=3,
        help="Consecutive detection frames required to confirm an ingredient (default: 3)"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="YOLO-World inference resolution (default: 416)"
    )
    parser.add_argument(
        "--detect-stride",
        type=int,
        default=None,
        help="Run detector every Nth frame (default: 3 for live camera to clear 30 FPS, 1 for video)"
    )
    parser.add_argument(
        "--audio",
        type=str,
        choices=["speech", "chime", "mute"],
        default="speech",
        help="Audio feedback mode: spoken alerts + chime, chime only, or mute (default: speech)"
    )
    parser.add_argument(
        "--log-events",
        type=str,
        default=None,
        help="Optional JSON path to save frame-level detections and state transitions"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening the OpenCV GUI window (for headless evaluation)"
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable background packaging label OCR text matching"
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Scan and list all connected camera device indices without starting"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Device Scanning Mode
    if args.scan:
        list_available_cameras()
        return

    print("==================================================")
    print("      AI-Powered Grocery Shopping Assistant       ")
    print("==================================================")

    # 2. Parse Recipe
    user_allergens = [a.strip().lower() for a in args.allergens.split(",") if a.strip()]
    if args.recipe and os.path.exists(args.recipe):
        print(f"[Main] Loading recipe from: {args.recipe}")
        ingredients = load_recipe_file(
            args.recipe,
            scale_factor=args.servings,
            user_allergens=user_allergens,
            exclude_allergens=args.exclude_allergens,
        )
    else:
        sample_path = os.path.join(os.path.dirname(__file__), "..", "recipes", "sample_pasta.txt")
        if os.path.exists(sample_path):
            print(f"[Main] Loading sample recipe from: {sample_path}")
            ingredients = load_recipe_file(
                sample_path,
                scale_factor=args.servings,
                user_allergens=user_allergens,
                exclude_allergens=args.exclude_allergens,
            )
        else:
            print("[Main] Parsing default built-in recipe...")
            ingredients = parse_recipe_text(
                DEFAULT_RECIPE,
                scale_factor=args.servings,
                user_allergens=user_allergens,
                exclude_allergens=args.exclude_allergens,
            )

    if not ingredients:
        print("[Error] No valid ingredients parsed. Exiting.")
        sys.exit(1)

    print(f"\n[Main] Target Shopping Checklist (servings scale={args.servings}x):")
    for idx, item in enumerate(ingredients, 1):
        qty_str = f"{item.quantity or ''} {item.unit or ''}".strip()
        allergen_note = f" [ALLERGEN: {', '.join(item.allergens)}]" if item.allergens else ""
        qty_label = f" ({qty_str})" if qty_str else ""
        print(f"  {idx}. {item.name}{qty_label}{allergen_note} (from: '{item.raw_text}')")

    # 3. Initialize Temporal Tracker, Audio Feedback & Packaging OCR
    tracker = ChecklistTracker(ingredients, confirmation_threshold=args.frames)
    skip_terms = [s.strip().lower() for s in args.skip.split(",") if s.strip()]
    if skip_terms:
        pre_skipped = tracker.mark_skipped_by_names(skip_terms)
        if pre_skipped:
            print(f"[Main] Pre-marked as DON'T NEED: {pre_skipped}")
    audio = AudioNotifier(mode=args.audio)
    ocr = None
    if not args.no_ocr:
        ocr = PackagingOCRClassifier(
            [(item.name, item.aliases) for item in tracker.get_items()],
            interval_sec=0.35,
        )
        if ocr.enabled:
            print("[Main] Packaging OCR label matching enabled (background thread).")

    # 4. Expand Visual Prompts with Food Synonyms / Packaging Aliases
    all_prompts = []
    seen = set()
    for item in tracker.get_items():
        if item.skipped:
            continue
        for alias in [item.name] + getattr(item, "aliases", []):
            if alias not in seen:
                all_prompts.append(alias)
                seen.add(alias)

    print(f"\n[Main] Setting {len(all_prompts)} visual recognition prompts (with aliases):")
    print(f"  {all_prompts}")

    # 5. Initialize YOLO-World Detector
    detector = YOLOWorldDetector(
        model_name=args.model,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
    )
    detector.set_classes(all_prompts)

    # 6. Connect Camera or Offline Video File
    # Live cameras use 960x540 (exact 2x downscale from GoPro 1080p) so capture/display clears 30 FPS
    capture_w, capture_h = (1280, 720) if args.video else (960, 540)
    try:
        grabber = FreshFrameGrabber(
            device_index=args.camera,
            width=capture_w,
            height=capture_h,
            video_path=args.video,
        )
    except Exception as e:
        print(f"\n[Camera Error] {e}")
        if not args.video:
            print("Tip: Run with '--camera 1' for FaceTime camera or '--video <path>' for offline replay.")
        sys.exit(1)

    detect_stride = args.detect_stride if args.detect_stride is not None else (1 if grabber.is_file else 3)
    detect_stride = max(1, detect_stride)

    print("\n[Main] Starting shopping assistant loop.")
    print(
        f"[Main] Sensitivity: conf={args.conf}, confirmation={args.frames} frames, "
        f"imgsz={args.imgsz}, detect_stride={detect_stride}, audio={args.audio}"
    )
    if not args.no_display:
        print("[Main] Display window will open. Press 'q' in the window to exit.\n")

    prev_time = time.time()
    session_start = prev_time
    fps = 0.0
    frame_idx = 0
    telemetry_events = []
    skip_mode = False
    last_detections = []

    window_name = "AI-Powered Grocery Shopping Assistant (CS 4701)"
    if not args.no_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, capture_w, capture_h)

    try:
        while True:
            ret, frame = grabber.read()
            if not ret or frame is None:
                if grabber.is_file:
                    print("[Main] Reached end of video stream.")
                    break
                time.sleep(0.01)
                continue

            frame_idx += 1
            curr_time = time.time()
            instant_fps = 1.0 / max(curr_time - prev_time, 1e-5)
            fps = instant_fps if frame_idx == 1 else (0.85 * fps + 0.15 * instant_fps)
            prev_time = curr_time

            run_detect = (detect_stride <= 1) or ((frame_idx - 1) % detect_stride == 0)
            detections = last_detections
            newly_spotted = []

            if run_detect:
                # Run open-vocabulary visual detection + async packaging OCR
                detections = detector.detect(frame)
                if detections:
                    summary_str = ", ".join([f"{d['name']} ({d['confidence']:.2f})" for d in detections])
                    print(f"[Vision] Frame {frame_idx}: {summary_str}", flush=True)

                detected_names = [d["name"] for d in detections]
                if ocr is not None and ocr.enabled:
                    ocr_matches, ocr_snippet = ocr.submit_and_poll(frame)
                    active_ocr = [
                        m for m in ocr_matches
                        if m in tracker.items and not tracker.items[m].found and not tracker.items[m].skipped
                    ]
                    contradictions = (
                        find_contradicting_words(ocr_snippet, list(tracker.items.keys()))
                        if (ocr_snippet and not active_ocr)
                        else []
                    )
                    if contradictions and detected_names:
                        print(f"[OCR] Suppressed visual hits {detected_names} due to label {contradictions}", flush=True)
                        detections = []
                        detected_names = []
                    elif active_ocr:
                        for m in active_ocr:
                            if m not in detected_names:
                                detected_names.append(m)
                        print(f"[OCR] Frame {frame_idx}: Label matched {active_ocr}", flush=True)

                last_detections = detections

                # Update temporal voting state & shelf alerts
                newly_spotted = tracker.update(detected_names)
                for spotted_name in newly_spotted:
                    spotted_item = tracker.items.get(spotted_name)
                    matched_allergens = spotted_item.allergens if (spotted_item and user_allergens) else []
                    audio.alert_spotted(spotted_name, allergens=matched_allergens)

            confirmed_this_frame = []
            if not args.no_display:
                display_frame = draw_hud(
                    frame=frame,
                    detections=detections,
                    tracker=tracker,
                    fps=fps,
                    confirmation_threshold=args.frames,
                    skip_mode=skip_mode,
                )
                cv2.imshow(window_name, display_frame)

                key = cv2.waitKey(1) & 0xFF
                if skip_mode:
                    if ord('1') <= key <= ord('9'):
                        tracker.toggle_skip_item(key - ord('0'))
                    elif key == ord('q'):
                        print("[Main] User requested exit.")
                        break
                    skip_mode = False
                else:
                    if key == ord('q') or key == 27:  # 'q' or ESC
                        print("[Main] User requested exit.")
                        break
                    elif key == ord('x') or key == ord('s'):
                        skip_mode = True
                    elif key == ord('d'):
                        tracker.skip_spotted()
                    elif ord('1') <= key <= ord('9'):
                        item_idx = key - ord('0')
                        tracker.toggle_item(item_idx)
                    elif key == ord(' ') or key == ord('c'):
                        confirmed_this_frame = tracker.confirm_spotted_to_cart()
                        if confirmed_this_frame:
                            audio.confirm_cart(
                                confirmed_this_frame,
                                remaining=tracker.get_summary()["remaining"],
                            )

            log_detections = detections if run_detect else []
            if args.log_events and (log_detections or newly_spotted or confirmed_this_frame):
                video_ts = (
                    (frame_idx / grabber.source_fps)
                    if grabber.is_file and grabber.source_fps > 0
                    else (curr_time - session_start)
                )
                telemetry_events.append({
                    "frame": frame_idx,
                    "timestamp_sec": round(video_ts, 3),
                    "fps": round(fps, 2),
                    "detections": [
                        {"name": d["name"], "confidence": round(d["confidence"], 4)}
                        for d in log_detections
                    ],
                    "newly_spotted": newly_spotted,
                    "confirmed": confirmed_this_frame,
                })

    except KeyboardInterrupt:
        print("\n[Main] Interrupted by user.")

    finally:
        if ocr is not None:
            ocr.close()
        grabber.release()
        if not args.no_display:
            cv2.destroyAllWindows()

        summary = tracker.get_summary()
        elapsed = max(time.time() - session_start, 1e-5)
        avg_fps = frame_idx / elapsed

        if args.log_events:
            log_dir = os.path.dirname(args.log_events)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            payload = {
                "config": {
                    "source": args.video if args.video else f"camera:{args.camera}",
                    "model": args.model,
                    "conf": args.conf,
                    "confirmation_frames": args.frames,
                    "servings": args.servings,
                    "user_allergens": user_allergens,
                },
                "frames_processed": frame_idx,
                "elapsed_sec": round(elapsed, 3),
                "avg_fps": round(avg_fps, 2),
                "summary": summary,
                "items": [
                    {
                        "name": item.name,
                        "quantity": item.quantity,
                        "unit": item.unit,
                        "allergens": item.allergens,
                        "in_view": item.in_view,
                        "found": item.found,
                        "skipped": item.skipped,
                    }
                    for item in tracker.get_items()
                ],
                "events": telemetry_events,
            }
            with open(args.log_events, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            print(f"[Main] Saved telemetry log to: {args.log_events}")

        # Print final shopping session report
        print("\n==================================================")
        print("           Shopping Session Summary               ")
        print("==================================================")
        print(f"Frames Processed:  {frame_idx} ({avg_fps:.1f} FPS avg)")
        print(f"Total Ingredients: {summary['total']}")
        print(f"Found / In Cart:   {summary['found']}")
        print(f"Don't Need / Skip: {summary.get('skipped', 0)}")
        print(f"Remaining Needed:  {summary['remaining']}")
        print("--------------------------------------------------")
        for item in tracker.get_items():
            if item.found:
                status = "[FOUND]"
            elif item.skipped:
                status = "[SKIPPED]"
            else:
                status = "[MISSING]"
            print(f" {status:9} {item.name}")
        print("==================================================\n")


if __name__ == "__main__":
    main()

