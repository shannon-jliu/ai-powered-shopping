"""
Computer Vision & Temporal Video Ablation Benchmark
Evaluates on Public Domain 1080p supermarket footage (data/videos/supermarket_grocery.webm)
and Wikimedia Commons produce photos (data/images/):
  1. Closed-Set YOLOv8s (COCO) vs. Open-Vocabulary YOLO-World v2
  2. Confidence Threshold Sweep (0.06 - 0.25)
  3. Temporal Voting Ablation: Single-Frame (N=1) vs. Multi-Frame (N=3, 5, 7)
Outputs JSON metrics, matplotlib charts, and an annotated demo video preview.
"""

import json
import os
import time
from typing import Dict, List, Set, Tuple

import torch  # noqa: F401 - Initialize PyTorch before numpy/cv2/matplotlib on macOS
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from transformers import OwlViTForObjectDetection, OwlViTProcessor
from ultralytics import YOLO

from src.detector import YOLOWorldDetector
from src.recipe_parser import get_visual_aliases
from src.tracker import ChecklistTracker
from src.ui import draw_hud


VIDEO_PATH = "data/videos/supermarket_grocery.webm"

# Ground-truth time intervals (inclusive frame indices @ 24 FPS) verified on supermarket_grocery.webm
VIDEO_TARGETS = [
    {"name": "apples", "raw_text": "2 apples"},
    {"name": "bananas", "raw_text": "1 bunch bananas"},
    {"name": "zucchini", "raw_text": "2 zucchini"},
    {"name": "brussels sprouts", "raw_text": "1 lb brussels sprouts"},
    {"name": "green beans", "raw_text": "1 lb green beans"},
    {"name": "eggplant", "raw_text": "1 eggplant"},
    # Distractor ingredients not present in the footage (measure false-positive rate)
    {"name": "red onion", "raw_text": "1 red onion"},
    {"name": "spaghetti", "raw_text": "1 box spaghetti"},
]

GROUND_TRUTH_INTERVALS: Dict[str, List[Tuple[int, int]]] = {
    "apples": [(107, 264)],
    "bananas": [(107, 264)],
    "zucchini": [(265, 806)],
    "brussels sprouts": [(265, 1350), (1700, 1861)],
    "green beans": [(265, 806), (1360, 1690)],
    "eggplant": [(1862, 2314)],
    "red onion": [],
    "spaghetti": [],
}

# Annotated 15 keyframes from supermarket_grocery.webm + 3 Wikimedia produce images
KEYFRAME_SPECS = [
    (160, {"apples", "bananas"}),
    (214, {"apples", "bananas"}),
    (360, {"brussels sprouts", "green beans", "zucchini"}),
    (480, {"brussels sprouts", "green beans", "zucchini"}),
    (576, {"brussels sprouts", "zucchini"}),
    (720, {"brussels sprouts", "green beans", "zucchini"}),
    (900, {"brussels sprouts"}),
    (1070, {"brussels sprouts"}),
    (1440, {"green beans"}),
    (1580, {"green beans"}),
    (1760, {"brussels sprouts"}),
    (1950, {"eggplant"}),
    (2140, {"eggplant"}),
    (2496, set()),  # Distractor bulk bins
    (2784, set()),  # Distractor bulk nuts/snacks
]

IMAGE_SPECS = [
    ("data/images/garlic.jpg", {"garlic"}),
    ("data/images/tomatoes.jpg", {"tomatoes"}),
    ("data/images/red_onion.jpg", {"red onion"}),
]


def _in_any_interval(frame_idx: int, intervals: List[Tuple[int, int]]) -> bool:
    return any(start <= frame_idx <= end for start, end in intervals)


def _map_det_to_target(det_name: str, items_by_key: Dict[str, List[str]]) -> List[str]:
    d = det_name.lower().strip()
    matched = []
    for key, aliases in items_by_key.items():
        if key in d or d in key or any(a in d or d in a for a in aliases):
            matched.append(key)
    return matched


def build_prompt_map(target_names: List[str]) -> Tuple[List[str], Dict[str, List[str]]]:
    items_by_key: Dict[str, List[str]] = {}
    all_prompts: List[str] = []
    seen = set()
    for name in target_names:
        aliases = get_visual_aliases(name)
        items_by_key[name] = aliases
        for p in [name] + aliases:
            if p not in seen:
                all_prompts.append(p)
                seen.add(p)
    return all_prompts, items_by_key


def load_eval_frames() -> List[Tuple[str, np.ndarray, Set[str]]]:
    samples = []
    cap = cv2.VideoCapture(VIDEO_PATH)
    for fidx, labels in KEYFRAME_SPECS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = cap.read()
        if ret and frame is not None:
            samples.append((f"video_f{fidx}", frame, labels))
    cap.release()

    for path, labels in IMAGE_SPECS:
        if os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                samples.append((os.path.basename(path), img, labels))
    return samples


def eval_closed_vs_open(samples: List[Tuple[str, np.ndarray, Set[str]]]) -> Dict:
    target_names = [t["name"] for t in VIDEO_TARGETS] + ["garlic", "tomatoes"]
    all_prompts, items_by_key = build_prompt_map(target_names)

    # 1. Closed-set YOLOv8s (COCO-80)
    coco_model = YOLO("yolov8s.pt")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        coco_model.fuse()
    except Exception:
        pass

    # Warmup (3 passes) so steady-state MPS latency is measured accurately
    for _ in range(3):
        coco_model.predict(source=samples[0][1], imgsz=640, device=device, conf=0.12, verbose=False)

    coco_tp = coco_fp = coco_fn = 0
    coco_times = []
    coco_to_target = {"apple": "apples", "banana": "bananas"}

    for _, frame, gold in samples:
        t0 = time.perf_counter()
        res = coco_model.predict(source=frame, imgsz=640, device=device, conf=0.12, verbose=False)
        coco_times.append(time.perf_counter() - t0)

        preds = set()
        if res and len(res) > 0:
            for b in res[0].boxes:
                cname = coco_model.names[int(b.cls[0].item())].lower()
                if cname in coco_to_target:
                    preds.add(coco_to_target[cname])
        coco_tp += len(preds & gold)
        coco_fp += len(preds - gold)
        coco_fn += len(gold - preds)

    # 2. Open-Vocabulary YOLO-World v2
    yw = YOLOWorldDetector(model_name="yolov8s-worldv2.pt", conf_threshold=0.05, imgsz=640)
    yw.set_classes(all_prompts)
    for _ in range(3):
        yw.detect(samples[0][1])  # Warmup MPS shaders/graphs

    raw_per_sample = []
    yw_times = []
    for sample_id, frame, gold in samples:
        t0 = time.perf_counter()
        dets = yw.detect(frame)
        yw_times.append(time.perf_counter() - t0)
        raw_per_sample.append((sample_id, dets, gold))

    # Threshold sweep for YOLO-World
    sweep = []
    for thr in [0.06, 0.09, 0.12, 0.15, 0.20, 0.25]:
        tp = fp = fn = 0
        for _, dets, gold in raw_per_sample:
            preds = set()
            for d in dets:
                if d["confidence"] >= thr:
                    preds.update(_map_det_to_target(d["name"], items_by_key))
            tp += len(preds & gold)
            fp += len(preds - gold)
            fn += len(gold - preds)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        sweep.append({
            "conf": thr, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        })

    # 3. Open-Vocabulary OWL-ViT baseline (CPU fallback because Apple MPS rejects float64 in OwlViTClassPredictionHead)
    owl_proc = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32", local_files_only=True)
    owl_model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32", local_files_only=True).eval()
    owl_queries = [f"a photo of {t}" for t in target_names]

    # Warmup 1 pass
    w_img = Image.fromarray(cv2.cvtColor(samples[0][1], cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        owl_inputs = owl_proc(text=[owl_queries], images=w_img, return_tensors="pt")
        owl_model(**owl_inputs)

    owl_tp = owl_fp = owl_fn = 0
    owl_times = []
    for _, frame, gold in samples:
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t0 = time.perf_counter()
        with torch.no_grad():
            inputs = owl_proc(text=[owl_queries], images=pil_img, return_tensors="pt")
            outputs = owl_model(**inputs)
            res = owl_proc.post_process_object_detection(
                outputs=outputs,
                target_sizes=torch.tensor([pil_img.size[::-1]]),
                threshold=0.10,
            )[0]
        owl_times.append(time.perf_counter() - t0)
        preds = {target_names[int(lbl.item())] for lbl in res["labels"]}
        owl_tp += len(preds & gold)
        owl_fp += len(preds - gold)
        owl_fn += len(gold - preds)

    owl_p = owl_tp / max(owl_tp + owl_fp, 1)
    owl_r = owl_tp / max(owl_tp + owl_fn, 1)
    owl_f1 = (2 * owl_p * owl_r / (owl_p + owl_r)) if (owl_p + owl_r) > 0 else 0.0

    coco_p = coco_tp / max(coco_tp + coco_fp, 1)
    coco_r = coco_tp / max(coco_tp + coco_fn, 1)
    coco_f1 = (2 * coco_p * coco_r / (coco_p + coco_r)) if (coco_p + coco_r) > 0 else 0.0
    yw_at_12 = next(row for row in sweep if row["conf"] == 0.12)

    return {
        "num_eval_frames": len(samples),
        "closed_set_yolov8s": {
            "supported_targets": 2,
            "total_targets": len(target_names),
            "tp": coco_tp, "fp": coco_fp, "fn": coco_fn,
            "precision": round(coco_p, 4),
            "recall": round(coco_r, 4),
            "f1": round(coco_f1, 4),
            "mean_latency_ms": round(float(np.mean(coco_times) * 1000), 2),
            "fps": round(float(1.0 / np.mean(coco_times)), 1),
        },
        "open_vocab_owlvit_cpu": {
            "supported_targets": len(target_names),
            "total_targets": len(target_names),
            "conf": 0.10,
            "tp": owl_tp, "fp": owl_fp, "fn": owl_fn,
            "precision": round(owl_p, 4),
            "recall": round(owl_r, 4),
            "f1": round(owl_f1, 4),
            "mean_latency_ms": round(float(np.mean(owl_times) * 1000), 2),
            "fps": round(float(1.0 / np.mean(owl_times)), 1),
        },
        "open_vocab_yolo_world_v2": {
            "supported_targets": len(target_names),
            "total_targets": len(target_names),
            **yw_at_12,
            "mean_latency_ms": round(float(np.mean(yw_times) * 1000), 2),
            "fps": round(float(1.0 / np.mean(yw_times)), 1),
        },
        "confidence_sweep": sweep,
    }


def eval_temporal_voting(frame_step: int = 4, conf_thr: float = 0.12) -> Dict:
    """
    Runs a single inference pass over supermarket_grocery.webm (sampled every `frame_step`
    frames -> 6 FPS effective sampling across 142.8s), then replays the identical stream
    through ChecklistTracker at N in [1, 3, 5, 7].
    """
    target_names = [t["name"] for t in VIDEO_TARGETS]
    all_prompts, _ = build_prompt_map(target_names)
    yw = YOLOWorldDetector(model_name="yolov8s-worldv2.pt", conf_threshold=conf_thr, imgsz=640)
    yw.set_classes(all_prompts)

    cap = cv2.VideoCapture(VIDEO_PATH)
    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    sampled_detections = []
    infer_times = []

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_step == 0:
            t0 = time.perf_counter()
            dets = yw.detect(frame)
            infer_times.append(time.perf_counter() - t0)
            sampled_detections.append((idx, [d["name"] for d in dets]))
            if len(sampled_detections) % 100 == 0:
                print(f"[Temporal Eval] Processed {len(sampled_detections)} sampled frames (video frame {idx})...", flush=True)
        idx += 1
    cap.release()

    duration_min = (idx / video_fps) / 60.0
    total_gt_intervals = sum(len(v) for v in GROUND_TRUTH_INTERVALS.values())

    ablation_rows = []
    for n_frames in [1, 3, 5, 7]:
        tracker = ChecklistTracker(VIDEO_TARGETS, confirmation_threshold=n_frames)
        prev_in_view = {k: False for k in tracker.items}
        flicker_transitions = 0
        fp_alert_frames = 0
        tp_alert_frames = 0
        spotted_intervals = set()
        latencies_sec = []

        # Track first alert timestamp per GT interval
        interval_first_alert: Dict[Tuple[str, int], int] = {}

        for fidx, det_names in sampled_detections:
            tracker.update(det_names)
            for key, item in tracker.items.items():
                if item.in_view != prev_in_view[key]:
                    if item.in_view:
                        flicker_transitions += 1
                    prev_in_view[key] = item.in_view

                is_gt = _in_any_interval(fidx, GROUND_TRUTH_INTERVALS.get(key, []))
                if item.in_view:
                    if is_gt:
                        tp_alert_frames += 1
                    else:
                        fp_alert_frames += 1

                    # Record latency for matching interval
                    for iv_idx, (start_f, end_f) in enumerate(GROUND_TRUTH_INTERVALS.get(key, [])):
                        if start_f <= fidx <= end_f:
                            spotted_intervals.add((key, iv_idx))
                            if (key, iv_idx) not in interval_first_alert:
                                interval_first_alert[(key, iv_idx)] = fidx
                                latencies_sec.append((fidx - start_f) / video_fps)

        # Count spurious triggers (transitions beyond true interval entries)
        extra_flickers = max(0, flicker_transitions - len(spotted_intervals))
        fp_rate_per_min = fp_alert_frames / max(duration_min, 1e-6)
        interval_recall = len(spotted_intervals) / max(total_gt_intervals, 1)

        ablation_rows.append({
            "temporal_window_N": n_frames,
            "interval_recall": round(interval_recall, 4),
            "intervals_detected": len(spotted_intervals),
            "total_intervals": total_gt_intervals,
            "mean_latency_sec": round(float(np.mean(latencies_sec)), 2) if latencies_sec else None,
            "total_alert_on_transitions": flicker_transitions,
            "flicker_noise_transitions": extra_flickers,
            "tp_alert_frames": tp_alert_frames,
            "fp_alert_frames": fp_alert_frames,
            "fp_frames_per_min": round(fp_rate_per_min, 2),
        })

    # Generate an 8-second annotated HUD preview clip on the produce aisle (f180..f380)
    demo_out = "benchmarks/results/supermarket_demo_preview.mp4"
    _render_demo_preview(demo_out, yw, start_frame=180, end_frame=380)

    return {
        "video_path": VIDEO_PATH,
        "total_video_frames": idx,
        "sampled_frames": len(sampled_detections),
        "video_duration_sec": round(idx / video_fps, 1),
        "mean_inference_fps_mps": round(float(1.0 / np.mean(infer_times)), 1),
        "temporal_ablation": ablation_rows,
        "demo_preview_video": demo_out,
    }


def _render_demo_preview(out_path: str, detector: YOLOWorldDetector, start_frame: int, end_frame: int):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cap = cv2.VideoCapture(VIDEO_PATH)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    tracker = ChecklistTracker(VIDEO_TARGETS[:6], confirmation_threshold=3)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    for fidx in range(start_frame, end_frame):
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.perf_counter()
        dets = detector.detect(frame)
        dt = max(time.perf_counter() - t0, 1e-5)
        tracker.update([d["name"] for d in dets])
        # Simulate user confirming an item into cart after sustained view
        if fidx in (250, 420):
            tracker.confirm_spotted_to_cart()
        annotated = draw_hud(frame.copy(), dets, tracker, fps=1.0 / dt, confirmation_threshold=3)
        writer.write(cv2.resize(annotated, (1280, 720)))

    cap.release()
    writer.release()


def plot_cv_charts(det_res: Dict, temp_res: Dict, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # 1. Closed-Set vs. OWL-ViT vs. Open-Vocabulary YOLO-World v2 Bar Chart
    c = det_res["closed_set_yolov8s"]
    owl = det_res["open_vocab_owlvit_cpu"]
    o = det_res["open_vocab_yolo_world_v2"]
    labels = ["Precision", "Recall", "F1 Score"]
    c_vals = [c["precision"] * 100, c["recall"] * 100, c["f1"] * 100]
    owl_vals = [owl["precision"] * 100, owl["recall"] * 100, owl["f1"] * 100]
    o_vals = [o["precision"] * 100, o["recall"] * 100, o["f1"] * 100]
    x = np.arange(len(labels))
    w = 0.25
    b1 = axes[0].bar(x - w, c_vals, w, label=f"Closed YOLOv8s ({c['fps']} FPS)", color="#94a3b8")
    b2 = axes[0].bar(x, owl_vals, w, label=f"OWL-ViT CPU ({owl['fps']} FPS)", color="#f59e0b")
    b3 = axes[0].bar(x + w, o_vals, w, label=f"YOLO-World v2 ({o['fps']} FPS)", color="#2563eb")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title(f"Detector Architecture Comparison (n={det_res['num_eval_frames']})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].legend(fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)
    for bar in list(b1) + list(b2) + list(b3):
        val = bar.get_height()
        axes[0].annotate(f"{val:.0f}%", (bar.get_x() + bar.get_width() / 2, val + 1.5),
                         ha="center", va="bottom", fontsize=7.5)

    # 2. Confidence Threshold Sweep
    sw = det_res["confidence_sweep"]
    confs = [r["conf"] for r in sw]
    axes[1].plot(confs, [r["precision"] * 100 for r in sw], marker="o", label="Precision", color="#ea580c")
    axes[1].plot(confs, [r["recall"] * 100 for r in sw], marker="s", label="Recall", color="#2563eb")
    axes[1].plot(confs, [r["f1"] * 100 for r in sw], marker="^", label="F1 Score", color="#16a34a")
    axes[1].axvline(0.12, color="#334155", linestyle="-.", alpha=0.7, label="Selected (0.12)")
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("YOLO-World Confidence Threshold")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("Confidence Calibration Curve")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # 3. Temporal Voting Flicker & False-Positive Reduction
    ta = temp_res["temporal_ablation"]
    ns = [r["temporal_window_N"] for r in ta]
    fp_mins = [r["fp_frames_per_min"] for r in ta]
    flickers = [r["flicker_noise_transitions"] for r in ta]
    ax3 = axes[2]
    ax3_r = ax3.twinx()
    l1 = ax3.plot(ns, fp_mins, marker="o", color="#dc2626", linewidth=2, label="FP Frames / min")
    l2 = ax3_r.plot(ns, flickers, marker="s", linestyle="--", color="#2563eb", linewidth=2, label="Flicker Toggles")
    ax3.set_xticks(ns)
    ax3.set_xlabel("Temporal Voting Threshold (N frames)")
    ax3.set_ylabel("False-Alert Frames / min", color="#dc2626")
    ax3_r.set_ylabel("Spurious Flicker Toggles", color="#2563eb")
    ax3.set_title("Temporal Voting Noise Reduction")
    ax3.grid(alpha=0.25)
    lines = l1 + l2
    ax3.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    os.makedirs("benchmarks/results", exist_ok=True)
    samples = load_eval_frames()
    det_res = eval_closed_vs_open(samples)
    temp_res = eval_temporal_voting(frame_step=6, conf_thr=0.12)

    results = {"detection_benchmark": det_res, "temporal_benchmark": temp_res}
    json_path = "benchmarks/results/cv_temporal_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    chart_path = "benchmarks/results/cv_temporal_charts.png"
    plot_cv_charts(det_res, temp_res, chart_path)

    print("\n=== Closed-Set vs. OWL-ViT vs. Open-Vocabulary YOLO-World v2 ===")
    c = det_res["closed_set_yolov8s"]
    owl = det_res["open_vocab_owlvit_cpu"]
    o = det_res["open_vocab_yolo_world_v2"]
    print(f"  Closed-Set YOLOv8s | Cov: {c['supported_targets']}/{c['total_targets']} | P={c['precision']*100:.1f}% R={c['recall']*100:.1f}% F1={c['f1']*100:.1f}% | {c['fps']} FPS")
    print(f"  OWL-ViT (CPU)      | Cov: {owl['supported_targets']}/{owl['total_targets']} | P={owl['precision']*100:.1f}% R={owl['recall']*100:.1f}% F1={owl['f1']*100:.1f}% | {owl['fps']} FPS")
    print(f"  YOLO-World v2      | Cov: {o['supported_targets']}/{o['total_targets']} | P={o['precision']*100:.1f}% R={o['recall']*100:.1f}% F1={o['f1']*100:.1f}% | {o['fps']} FPS")

    print("\n=== Temporal Voting Ablation (142.8s Supermarket Video) ===")
    for r in temp_res["temporal_ablation"]:
        print(
            f"  N={r['temporal_window_N']} | Recall={r['interval_recall']*100:5.1f}% ({r['intervals_detected']}/{r['total_intervals']}) | "
            f"Flickers={r['flicker_noise_transitions']:2d} | FP/min={r['fp_frames_per_min']:5.1f} | "
            f"Latency={r['mean_latency_sec']}s"
        )
    print(f"\nSaved JSON: {json_path}\nSaved charts: {chart_path}\nSaved preview: {temp_res['demo_preview_video']}")


if __name__ == "__main__":
    main()
