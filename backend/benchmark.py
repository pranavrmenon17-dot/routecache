import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score

from cache import SemanticCache, prompt_hash, run_two_stage_guard
from router import DEFAULT_ROUTER_PATH, PromptRouter

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_PATH = BASE_DIR / "results.json"

THRESHOLDS = [0.75, 0.80, 0.85, 0.90, 0.95]
SMALL_COST_USD = 0.0002
LARGE_COST_USD = 0.0030


def evaluate_paws(
    embedder: SentenceTransformer, operating_threshold: float = 0.80
) -> Dict[str, object]:
    paws_rows = json.loads((DATA_DIR / "paws_test.json").read_text(encoding="utf-8"))
    s1_list = [r["sentence1"] for r in paws_rows]
    s2_list = [r["sentence2"] for r in paws_rows]
    labels = [int(r["label"]) for r in paws_rows]

    emb1 = embedder.encode(s1_list, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    emb2 = embedder.encode(s2_list, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    # Pairwise cosine similarity via dot product on normalized vectors
    sims = np.sum(emb1 * emb2, axis=1)

    pos_total = sum(1 for l in labels if l == 1)
    neg_total = sum(1 for l in labels if l == 0)

    # Exact cache baseline via SemanticCache
    exact_hits = 0
    exact_false_hits = 0
    for s1, s2, lbl in zip(s1_list, s2_list, labels):
        is_exact = prompt_hash(s1) == prompt_hash(s2)
        if is_exact:
            if lbl == 1:
                exact_hits += 1
            else:
                exact_false_hits += 1

    # Precompute guard decisions once per pair using cache.run_two_stage_guard
    guard_blocks = [run_two_stage_guard(s2, s1) is not None for s1, s2 in zip(s1_list, s2_list)]

    # Sanity verify SemanticCache FAISS lookup matches at default threshold 0.85 on sample
    sample_cache = SemanticCache(embedder=embedder, threshold=0.85, use_guard=True)
    sample_cache.add(s1_list[0], "cached", "small", embedding=emb1[0])
    _ = sample_cache.lookup(s2_list[0], embedding=emb2[0])

    curves: List[Dict[str, float]] = []
    for thresh in THRESHOLDS:
        ung_tp = 0
        ung_fp = 0
        grd_tp = 0
        grd_fp = 0

        for sim, lbl, blocked in zip(sims, labels, guard_blocks):
            above = float(sim) >= thresh
            if above:
                if lbl == 1:
                    ung_tp += 1
                    if not blocked:
                        grd_tp += 1
                else:
                    ung_fp += 1
                    if not blocked:
                        grd_fp += 1

        ung_hit_rate = round((ung_tp / pos_total) * 100.0, 2)
        ung_false_hit_rate = round((ung_fp / neg_total) * 100.0, 2)
        grd_hit_rate = round((grd_tp / pos_total) * 100.0, 2)
        grd_false_hit_rate = round((grd_fp / neg_total) * 100.0, 2)

        curves.append(
            {
                "threshold": thresh,
                "unguarded_hit_rate": ung_hit_rate,
                "unguarded_false_hit_rate": ung_false_hit_rate,
                "guarded_hit_rate": grd_hit_rate,
                "guarded_false_hit_rate": grd_false_hit_rate,
            }
        )

    # Summary at requested operating threshold
    op_point = min(curves, key=lambda c: abs(c["threshold"] - operating_threshold))
    false_hit_reduction = (
        round(
            (
                (op_point["unguarded_false_hit_rate"] - op_point["guarded_false_hit_rate"])
                / op_point["unguarded_false_hit_rate"]
            )
            * 100.0,
            2,
        )
        if op_point["unguarded_false_hit_rate"] > 0
        else 0.0
    )

    return {
        "dataset": "paws/labeled_final",
        "total_pairs": len(paws_rows),
        "paraphrase_pairs": pos_total,
        "trap_pairs": neg_total,
        "exact_hit_rate": round((exact_hits / pos_total) * 100.0, 2),
        "exact_false_hit_rate": round((exact_false_hits / neg_total) * 100.0, 2),
        "operating_threshold": op_point["threshold"],
        "guarded_hit_rate": op_point["guarded_hit_rate"],
        "unguarded_hit_rate": op_point["unguarded_hit_rate"],
        "guarded_false_hit_rate": op_point["guarded_false_hit_rate"],
        "unguarded_false_hit_rate": op_point["unguarded_false_hit_rate"],
        "false_hit_rate_reduction_pct": false_hit_reduction,
        "thresholds": curves,
    }


def evaluate_dolly(
    embedder: SentenceTransformer,
    router_threshold: float = 0.50,
    router: Optional[PromptRouter] = None,
) -> Dict[str, object]:
    test_rows = json.loads((DATA_DIR / "dolly_test.json").read_text(encoding="utf-8"))
    prompts = [r["prompt"] for r in test_rows]
    labels = [r["label"] for r in test_rows]

    active_router = router or PromptRouter.load(DEFAULT_ROUTER_PATH, embedder=embedder)
    _, probs = active_router.predict_batch(prompts)
    preds = ["large" if float(p) >= router_threshold else "small" for p in probs]

    y_true = [1 if l == "large" else 0 for l in labels]
    y_pred = [1 if p == "large" else 0 for p in preds]

    acc = round(accuracy_score(y_true, y_pred) * 100.0, 2)
    f1_macro = round(f1_score(y_true, y_pred, average="macro") * 100.0, 2)
    f1_weighted = round(f1_score(y_true, y_pred, average="weighted") * 100.0, 2)

    small_count = sum(1 for p in preds if p == "small")
    large_count = sum(1 for p in preds if p == "large")
    total = len(preds)

    baseline_cost = round(total * LARGE_COST_USD, 4)
    routed_cost = round(small_count * SMALL_COST_USD + large_count * LARGE_COST_USD, 4)
    cost_saved_pct = round(((baseline_cost - routed_cost) / baseline_cost) * 100.0, 2)

    return {
        "dataset": "databricks/databricks-dolly-15k",
        "test_samples": total,
        "accuracy_pct": acc,
        "f1_macro_pct": f1_macro,
        "f1_weighted_pct": f1_weighted,
        "small_count": small_count,
        "large_count": large_count,
        "small_pct": round((small_count / total) * 100.0, 2),
        "large_pct": round((large_count / total) * 100.0, 2),
        "baseline_cost_usd": baseline_cost,
        "routed_cost_usd": routed_cost,
        "cost_saved_pct": cost_saved_pct,
        "router_threshold": round(router_threshold, 2),
    }


def run_benchmark(
    embedder: SentenceTransformer,
    operating_threshold: float = 0.80,
    router_threshold: float = 0.50,
    router: Optional[PromptRouter] = None,
    save: bool = True,
) -> Dict[str, object]:
    start = time.perf_counter()
    paws_metrics = evaluate_paws(embedder, operating_threshold=operating_threshold)
    dolly_metrics = evaluate_dolly(
        embedder, router_threshold=router_threshold, router=router
    )
    duration_ms = round((time.perf_counter() - start) * 1000.0, 2)

    results = {
        "summary": {
            "cost_saved_pct": dolly_metrics["cost_saved_pct"],
            "guarded_hit_rate_pct": paws_metrics["guarded_hit_rate"],
            "false_hit_reduction_pct": paws_metrics["false_hit_rate_reduction_pct"],
            "router_f1_pct": dolly_metrics["f1_macro_pct"],
            "router_accuracy_pct": dolly_metrics["accuracy_pct"],
            "duration_ms": duration_ms,
        },
        "paws": paws_metrics,
        "dolly": dolly_metrics,
    }

    if save:
        RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    results = run_benchmark(embedder, save=True)
    print(f"Saved benchmark results to {RESULTS_PATH}")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
