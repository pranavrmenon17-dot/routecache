import json
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from router import DEFAULT_ROUTER_PATH, PromptRouter

DATA_DIR = Path(__file__).resolve().parent / "data"
SMALL_COST_USD = 0.0002
LARGE_COST_USD = 0.0030


def main() -> None:
    train_data = json.loads((DATA_DIR / "dolly_train.json").read_text(encoding="utf-8"))
    test_data = json.loads((DATA_DIR / "dolly_test.json").read_text(encoding="utf-8"))

    train_prompts = [r["prompt"] for r in train_data]
    train_labels = [r["label"] for r in train_data]
    test_prompts = [r["prompt"] for r in test_data]
    test_labels = [r["label"] for r in test_data]

    router = PromptRouter()
    router.fit(train_prompts, train_labels)
    router.save(DEFAULT_ROUTER_PATH)

    preds, _ = router.predict_batch(test_prompts)
    y_true = [1 if lbl == "large" else 0 for lbl in test_labels]
    y_pred = [1 if p == "large" else 0 for p in preds]

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)

    small_count = sum(1 for p in preds if p == "small")
    large_count = sum(1 for p in preds if p == "large")
    baseline_cost = len(preds) * LARGE_COST_USD
    routed_cost = small_count * SMALL_COST_USD + large_count * LARGE_COST_USD
    cost_saved_pct = ((baseline_cost - routed_cost) / baseline_cost) * 100.0

    print(f"Saved router to {DEFAULT_ROUTER_PATH}")
    print(f"Dolly-15k Test Accuracy: {acc:.4f}")
    print(f"Dolly-15k Test Macro F1: {f1_macro:.4f}, Weighted F1: {f1_weighted:.4f}")
    print(f"Large Precision: {prec:.4f}, Large Recall: {rec:.4f}")
    print(
        f"Routing Split -> small: {small_count} ({small_count/len(preds)*100:.1f}%), "
        f"large: {large_count} ({large_count/len(preds)*100:.1f}%)"
    )
    print(
        f"Cost: ${routed_cost:.4f} vs always-large ${baseline_cost:.4f} "
        f"(Saved {cost_saved_pct:.2f}%)"
    )


if __name__ == "__main__":
    main()
