"""
Evaluates the Recipe NLP Pipeline on the 50-recipe real public benchmark (534 lines)
and the 30-pair semantic equivalence / substitution test set.
Outputs JSON metrics and matplotlib visualizations under benchmarks/results/.
"""

import json
import os
import re
from typing import Dict, List, Tuple

import torch  # noqa: F401 - Initialize PyTorch before numpy/sklearn/matplotlib on macOS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from src.recipe_parser import (
    clean_text_heuristically,
    get_canonicalizer,
    parse_recipe_line,
)


def _normalize_tokens(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
    return [t for t in cleaned.split() if t]


def _token_f1(pred: str, target: str) -> Tuple[float, float, float]:
    pred_toks = _normalize_tokens(pred)
    targ_toks = _normalize_tokens(target)
    if not pred_toks or not targ_toks:
        return 0.0, 0.0, 0.0

    pred_counts: Dict[str, int] = {}
    for t in pred_toks:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    targ_counts: Dict[str, int] = {}
    for t in targ_toks:
        targ_counts[t] = targ_counts.get(t, 0) + 1

    overlap = sum(min(pred_counts[t], targ_counts.get(t, 0)) for t in pred_counts)
    prec = overlap / len(pred_toks)
    rec = overlap / len(targ_toks)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate_extraction(dataset: List[dict]) -> Dict:
    models = {"heuristic_baseline": [], "crf_nlp_pipeline": []}
    allergen_tp = allergen_fp = allergen_fn = 0
    error_examples = []

    for recipe in dataset:
        for item in recipe["ingredients"]:
            raw = item["raw_line"]
            gold = item["expected_name"]
            gold_norm = " ".join(_normalize_tokens(gold))

            # 1. Heuristic Baseline
            heur_pred = clean_text_heuristically(raw)
            heur_norm = " ".join(_normalize_tokens(heur_pred))
            _, _, heur_f1 = _token_f1(heur_pred, gold)
            models["heuristic_baseline"].append({
                "em": int(heur_norm == gold_norm),
                "f1": heur_f1,
                "core_match": int(bool(heur_norm and (heur_norm in gold_norm or gold_norm in heur_norm))),
            })

            # 2. CRF NLP Pipeline (ingredient-parser-nlp + fallback)
            parsed = parse_recipe_line(raw)
            crf_pred = parsed.name if parsed else ""
            crf_norm = " ".join(_normalize_tokens(crf_pred))
            _, _, crf_f1 = _token_f1(crf_pred, gold)
            is_em = int(crf_norm == gold_norm)
            models["crf_nlp_pipeline"].append({
                "em": is_em,
                "f1": crf_f1,
                "core_match": int(bool(crf_norm and (crf_norm in gold_norm or gold_norm in crf_norm))),
            })

            if not is_em and len(error_examples) < 12:
                error_examples.append({
                    "raw": raw,
                    "expected": gold,
                    "heuristic_pred": heur_pred,
                    "crf_pred": crf_pred,
                    "crf_f1": round(crf_f1, 3),
                })

            # Allergen tagging evaluation
            pred_allergens = set(parsed.allergens if parsed else [])
            gold_allergens = set(item["expected_allergens"])
            allergen_tp += len(pred_allergens & gold_allergens)
            allergen_fp += len(pred_allergens - gold_allergens)
            allergen_fn += len(gold_allergens - pred_allergens)

    summary = {}
    for name, rows in models.items():
        n = len(rows)
        summary[name] = {
            "num_lines": n,
            "exact_match": round(sum(r["em"] for r in rows) / n, 4),
            "token_f1": round(sum(r["f1"] for r in rows) / n, 4),
            "core_inclusion_rate": round(sum(r["core_match"] for r in rows) / n, 4),
        }

    all_prec = allergen_tp / max(allergen_tp + allergen_fp, 1)
    all_rec = allergen_tp / max(allergen_tp + allergen_fn, 1)
    all_f1 = (2 * all_prec * all_rec / (all_prec + all_rec)) if (all_prec + all_rec) > 0 else 0.0

    return {
        "extraction_metrics": summary,
        "allergen_metrics": {
            "tp": allergen_tp,
            "fp": allergen_fp,
            "fn": allergen_fn,
            "precision": round(all_prec, 4),
            "recall": round(all_rec, 4),
            "f1": round(all_f1, 4),
        },
        "sample_mismatches": error_examples,
    }


def evaluate_semantic_canonicalization(pairs: List[dict]) -> Dict:
    canon = get_canonicalizer()
    scored = []
    for p in pairs:
        sim = canon.similarity(p["recipe_term"], p["store_term"])
        scored.append({**p, "similarity": round(sim, 4)})

    y_true = [1 if r["is_match"] else 0 for r in scored]
    y_scores = [r["similarity"] for r in scored]
    pos_sims = [r["similarity"] for r in scored if r["is_match"]]
    neg_sims = [r["similarity"] for r in scored if not r["is_match"]]

    thresholds = [round(t, 2) for t in np.arange(0.35, 0.86, 0.05)]
    sweep = []
    for thr in thresholds:
        tp = fp = tn = fn = 0
        for r in scored:
            pred = r["similarity"] >= thr
            gold = r["is_match"]
            if pred and gold:
                tp += 1
            elif pred and not gold:
                fp += 1
            elif not pred and not gold:
                tn += 1
            else:
                fn += 1
        acc = (tp + tn) / len(scored)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        sweep.append({
            "threshold": thr,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        })

    best_row = max(sweep, key=lambda r: (r["f1"], r["accuracy"]))
    return {
        "num_pairs": len(scored),
        "auroc": round(float(roc_auc_score(y_true, y_scores)), 4),
        "mean_positive_similarity": round(float(np.mean(pos_sims)), 4),
        "mean_negative_similarity": round(float(np.mean(neg_sims)), 4),
        "best_threshold": best_row,
        "threshold_sweep": sweep,
        "pair_scores": scored,
    }


def plot_results(ext_res: Dict, sem_res: Dict, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: Heuristic vs. CRF NLP Extraction
    heur = ext_res["extraction_metrics"]["heuristic_baseline"]
    crf = ext_res["extraction_metrics"]["crf_nlp_pipeline"]
    metrics = ["Exact Match", "Token F1", "Core Match"]
    heur_vals = [heur["exact_match"] * 100, heur["token_f1"] * 100, heur["core_inclusion_rate"] * 100]
    crf_vals = [crf["exact_match"] * 100, crf["token_f1"] * 100, crf["core_inclusion_rate"] * 100]

    x = np.arange(len(metrics))
    width = 0.34
    bars1 = axes[0].bar(x - width / 2, heur_vals, width, label="Regex Heuristic", color="#94a3b8")
    bars2 = axes[0].bar(x + width / 2, crf_vals, width, label="CRF NLP Pipeline", color="#2563eb")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title(f"50-Recipe Entity Extraction (n={crf['num_lines']} lines)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[0].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5),
                         ha="center", va="bottom", fontsize=8)

    # Right: Semantic Similarity Threshold Sweep
    sweep = sem_res["threshold_sweep"]
    thrs = [r["threshold"] for r in sweep]
    axes[1].plot(thrs, [r["accuracy"] * 100 for r in sweep], marker="o", label="Accuracy", color="#2563eb")
    axes[1].plot(thrs, [r["f1"] * 100 for r in sweep], marker="s", label="F1 Score", color="#16a34a")
    axes[1].plot(thrs, [r["precision"] * 100 for r in sweep], linestyle="--", label="Precision", color="#ea580c")
    axes[1].plot(thrs, [r["recall"] * 100 for r in sweep], linestyle=":", label="Recall", color="#9333ea")
    axes[1].axvline(sem_res["best_threshold"]["threshold"], color="#334155", linestyle="-.", alpha=0.6,
                    label=f"Best ({sem_res['best_threshold']['threshold']:.2f})")
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("Cosine Similarity Threshold (all-MiniLM-L6-v2)")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title(f"Semantic Canonicalization (AUROC={sem_res['auroc']:.3f})")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    with open("benchmarks/nlp_50_recipes.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)
    with open("benchmarks/semantic_similarity_pairs.json", "r", encoding="utf-8") as f:
        pairs = json.load(f)

    ext_res = evaluate_extraction(dataset)
    sem_res = evaluate_semantic_canonicalization(pairs)

    results = {
        "num_recipes": len(dataset),
        **ext_res,
        "semantic_canonicalization": sem_res,
    }

    os.makedirs("benchmarks/results", exist_ok=True)
    json_out = "benchmarks/results/nlp_benchmark_results.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    chart_out = "benchmarks/results/nlp_benchmark_charts.png"
    plot_results(ext_res, sem_res, chart_out)

    print("\n=== 50-Recipe NLP Extraction Benchmark ===")
    for model_name, m in ext_res["extraction_metrics"].items():
        print(
            f"  {model_name:20s} | EM: {m['exact_match']*100:5.1f}% | "
            f"Token F1: {m['token_f1']*100:5.1f}% | Core Match: {m['core_inclusion_rate']*100:5.1f}%"
        )
    am = ext_res["allergen_metrics"]
    print(f"  Allergen Tagging     | P: {am['precision']*100:5.1f}% | R: {am['recall']*100:5.1f}% | F1: {am['f1']*100:5.1f}%")

    print("\n=== Semantic Canonicalization Benchmark (all-MiniLM-L6-v2) ===")
    print(f"  AUROC: {sem_res['auroc']:.4f}")
    print(f"  Mean Synonym Sim:  {sem_res['mean_positive_similarity']:.4f}")
    print(f"  Mean Negative Sim: {sem_res['mean_negative_similarity']:.4f}")
    bt = sem_res["best_threshold"]
    print(
        f"  Best Threshold={bt['threshold']} -> Acc={bt['accuracy']*100:.1f}%, "
        f"F1={bt['f1']*100:.1f}% (P={bt['precision']*100:.1f}%, R={bt['recall']*100:.1f}%)"
    )
    print(f"\nSaved results to {json_out} and {chart_out}")


if __name__ == "__main__":
    main()
