"""
Packaging OCR vs. Vision-Only Evaluation Benchmark
Compares YOLO-World Vision-Only against Vision + PackagingOCRClassifier
across real retail product photos and clean printed grocery label stimuli
(measuring Precision, Recall, F1, latency, and negative distractor rejection).
"""

import json
import os
import subprocess
import time
from typing import Dict, List, Set, Tuple

import torch  # noqa: F401 - Initialize PyTorch before numpy/cv2/matplotlib on macOS
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.detector import YOLOWorldDetector
from src.ocr import _find_tesseract, _preprocess_for_ocr, match_text_to_targets
from src.recipe_parser import get_visual_aliases


TARGETS = [
    "mozzarella cheese",
    "crushed tomatoes",
    "spaghetti",
    "olive oil",
    "red onion",
]


def _build_synthetic_label(lines: List[str], out_path: str, bg=(242, 242, 242), fg=(20, 20, 20)):
    img = np.full((280, 560, 3), bg, dtype=np.uint8)
    y = 75
    for idx, text in enumerate(lines):
        scale = 1.05 if idx == 1 else 0.85
        cv2.putText(img, text, (35, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 2)
        y += 65
    cv2.imwrite(out_path, img)


def run_benchmark() -> Dict:
    os.makedirs("benchmarks/results/ocr_stimuli", exist_ok=True)
    tess = _find_tesseract()
    if not tess:
        raise RuntimeError("tesseract binary not found on system.")

    # Build printed retail label stimuli (positives + close negative distractors)
    stimuli_specs: List[Tuple[str, str, Set[str], str]] = [
        ("real_mozzarella_pouch", "data/images/pkg_mozzarella_cheese.jpg", {"mozzarella cheese"}, "real_photo"),
        ("real_olive_oil_bottle", "data/images/pkg_olive_oil.jpg", {"olive oil"}, "real_photo"),
    ]

    printed_labels = [
        ("label_mozzarella", ["FANCY SHREDDED", "MOZZARELLA CHEESE", "NET WT 8 OZ"], {"mozzarella cheese"}),
        ("label_crushed_tomatoes", ["SAN MARZANO", "CRUSHED TOMATOES", "28 OZ CAN"], {"crushed tomatoes"}),
        ("label_spaghetti", ["ITALIAN PASTA", "SPAGHETTI NO. 5", "16 OZ BOX"], {"spaghetti"}),
        ("label_olive_oil", ["COLD PRESSED", "EXTRA VIRGIN OLIVE OIL", "500 ML"], {"olive oil"}),
        ("neg_cheddar_cheese", ["WISCONSIN", "SHARP CHEDDAR CHEESE", "NET WT 8 OZ"], set()),
        ("neg_apple_juice", ["100% PRESSED", "ORGANIC APPLE JUICE", "64 FL OZ"], set()),
    ]
    for name, lines, gold in printed_labels:
        path = os.path.join("benchmarks/results/ocr_stimuli", f"{name}.png")
        _build_synthetic_label(lines, path)
        stimuli_specs.append((name, path, gold, "printed_label"))

    prompts = []
    aliases_by_target = []
    for t in TARGETS:
        al = get_visual_aliases(t)
        aliases_by_target.append((t, al))
        prompts.extend([t] + al)
    prompts = list(dict.fromkeys(prompts))

    yw = YOLOWorldDetector(model_name="yolov8s-worldv2.pt", conf_threshold=0.12, imgsz=640)
    yw.set_classes(prompts)
    # Warmup
    yw.detect(cv2.imread(stimuli_specs[0][1]))

    def map_vision_preds(dets: List[dict]) -> Set[str]:
        out = set()
        for d in dets:
            dn = d["name"].lower()
            for t, al in aliases_by_target:
                if t in dn or dn in t or any(a in dn or dn in a for a in al):
                    out.add(t)
        return out

    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    rows = []
    vis_tp = vis_fp = vis_fn = 0
    fus_tp = fus_fp = fus_fn = 0
    ocr_latencies_ms = []

    for sid, path, gold, kind in stimuli_specs:
        img = cv2.imread(path)
        if img is None:
            continue

        vis_preds = map_vision_preds(yw.detect(img))

        t0 = time.perf_counter()
        gray = _preprocess_for_ocr(img)
        ok, buf = cv2.imencode(".png", gray)
        res = subprocess.run([tess, "stdin", "stdout", "--psm", "11"], input=buf.tobytes(), env=env, capture_output=True)
        ocr_text = res.stdout.decode("utf-8", errors="ignore")
        ocr_preds = set(match_text_to_targets(ocr_text, aliases_by_target))
        ocr_ms = (time.perf_counter() - t0) * 1000.0
        ocr_latencies_ms.append(ocr_ms)

        fused_preds = vis_preds | ocr_preds

        vis_tp += len(vis_preds & gold)
        vis_fp += len(vis_preds - gold)
        vis_fn += len(gold - vis_preds)

        fus_tp += len(fused_preds & gold)
        fus_fp += len(fused_preds - gold)
        fus_fn += len(gold - fused_preds)

        rows.append({
            "id": sid,
            "kind": kind,
            "gold": sorted(gold),
            "vision_preds": sorted(vis_preds),
            "ocr_preds": sorted(ocr_preds),
            "fused_preds": sorted(fused_preds),
            "ocr_latency_ms": round(ocr_ms, 1),
        })

    def _metrics(tp, fp, fn):
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    summary = {
        "num_samples": len(rows),
        "mean_ocr_latency_ms": round(float(np.mean(ocr_latencies_ms)), 1),
        "vision_only": _metrics(vis_tp, vis_fp, vis_fn),
        "vision_plus_ocr": _metrics(fus_tp, fus_fp, fus_fn),
        "samples": rows,
    }

    with open("benchmarks/results/ocr_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Bar chart
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    metrics = ["Precision", "Recall", "F1 Score"]
    v = summary["vision_only"]
    f_res = summary["vision_plus_ocr"]
    v_vals = [v["precision"] * 100, v["recall"] * 100, v["f1"] * 100]
    f_vals = [f_res["precision"] * 100, f_res["recall"] * 100, f_res["f1"] * 100]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, v_vals, w, label="YOLO-World Only", color="#94a3b8")
    b2 = ax.bar(x + w / 2, f_vals, w, label="YOLO-World + Packaging OCR", color="#16a34a")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title(f"Packaged Product Recognition (n={len(rows)}, OCR={summary['mean_ocr_latency_ms']}ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig("benchmarks/results/ocr_benchmark_charts.png", dpi=180)
    plt.close(fig)

    print("\n=== Vision-Only vs. Vision + Packaging OCR ===")
    print(f"  YOLO-World Only     | P={v['precision']*100:.1f}% R={v['recall']*100:.1f}% F1={v['f1']*100:.1f}%")
    print(f"  YOLO-World + OCR    | P={f_res['precision']*100:.1f}% R={f_res['recall']*100:.1f}% F1={f_res['f1']*100:.1f}% (OCR {summary['mean_ocr_latency_ms']} ms/call)")
    return summary


if __name__ == "__main__":
    run_benchmark()
