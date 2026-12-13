"""
User Study Analysis & Visualization Script (Counterbalanced A/B Trials + NASA-TLX)
Reads participant trial data from a CSV matching benchmarks/user_study_template.csv,
computes paired summary statistics (Manual vs. AI-Assisted), runs paired t-tests,
and saves plots under benchmarks/results/user_study_charts.png.
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


TLX_COLS = [
    "tlx_mental", "tlx_physical", "tlx_temporal",
    "tlx_performance", "tlx_effort", "tlx_frustration",
]


def analyze(csv_path: str, out_dir: str = "benchmarks/results"):
    df = pd.read_csv(csv_path).dropna(subset=["completion_time_sec"])
    if df.empty:
        print(f"[Error] No completed trial rows found in {csv_path}.")
        sys.exit(1)

    df["task_recall"] = df["items_found"] / df["items_required"].clip(lower=1)
    df["tlx_overall"] = df[TLX_COLS].mean(axis=1)

    manual = df[df["condition"] == "manual"].set_index("participant_id")
    ai = df[df["condition"] == "ai_assisted"].set_index("participant_id")
    common_ids = manual.index.intersection(ai.index)
    if len(common_ids) == 0:
        print("[Error] Need paired 'manual' and 'ai_assisted' rows per participant_id.")
        sys.exit(1)

    manual = manual.loc[common_ids]
    ai = ai.loc[common_ids]

    metrics = [
        ("completion_time_sec", "Completion Time (s)"),
        ("task_recall", "Task Recall (0-1)"),
        ("false_positives", "Incorrect Items (FP)"),
        ("lookaway_count", "Phone/List Lookaways"),
        ("tlx_overall", "NASA-TLX Mean (1-20)"),
    ]

    summary = {"num_participants": int(len(common_ids)), "comparisons": {}}
    print(f"\n=== User Study Analysis (N={len(common_ids)} paired participants) ===")
    for col, label in metrics:
        m_vals = manual[col].astype(float).values
        a_vals = ai[col].astype(float).values
        t_stat, p_val = stats.ttest_rel(a_vals, m_vals) if len(common_ids) >= 2 else (np.nan, np.nan)
        summary["comparisons"][col] = {
            "label": label,
            "manual_mean": round(float(np.mean(m_vals)), 3),
            "manual_sd": round(float(np.std(m_vals, ddof=1)) if len(m_vals) > 1 else 0.0, 3),
            "ai_mean": round(float(np.mean(a_vals)), 3),
            "ai_sd": round(float(np.std(a_vals, ddof=1)) if len(a_vals) > 1 else 0.0, 3),
            "p_value": None if np.isnan(p_val) else round(float(p_val), 4),
        }
        print(
            f"  {label:24s} | Manual: {np.mean(m_vals):6.2f} | "
            f"AI: {np.mean(a_vals):6.2f} | p={p_val:.4f}"
        )

    os.makedirs(out_dir, exist_ok=True)
    json_out = os.path.join(out_dir, "user_study_results.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot objective metrics & NASA-TLX comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    obj_cols = ["completion_time_sec", "lookaway_count", "false_positives"]
    obj_labels = ["Time (s)", "Lookaways", "False Positives"]
    x = np.arange(len(obj_cols))
    w = 0.34
    m_means = [summary["comparisons"][c]["manual_mean"] for c in obj_cols]
    a_means = [summary["comparisons"][c]["ai_mean"] for c in obj_cols]
    axes[0].bar(x - w / 2, m_means, w, label="Manual List", color="#94a3b8")
    axes[0].bar(x + w / 2, a_means, w, label="AI Assistant", color="#2563eb")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(obj_labels)
    axes[0].set_title(f"Task Performance (N={len(common_ids)})")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    tlx_labels = [c.replace("tlx_", "").capitalize() for c in TLX_COLS]
    tx = np.arange(len(TLX_COLS))
    axes[1].bar(tx - w / 2, [manual[c].mean() for c in TLX_COLS], w, label="Manual List", color="#94a3b8")
    axes[1].bar(tx + w / 2, [ai[c].mean() for c in TLX_COLS], w, label="AI Assistant", color="#16a34a")
    axes[1].set_xticks(tx)
    axes[1].set_xticklabels(tlx_labels, rotation=20, ha="right")
    axes[1].set_ylabel("NASA-TLX Rating")
    axes[1].set_title("Cognitive Workload Subscales")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    chart_out = os.path.join(out_dir, "user_study_charts.png")
    plt.savefig(chart_out, dpi=180)
    plt.close(fig)
    print(f"Saved results to {json_out} and {chart_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="benchmarks/user_study_template.csv")
    args = parser.parse_args()
    analyze(args.csv)
