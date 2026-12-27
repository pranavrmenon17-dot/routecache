import json
import os
import random
from pathlib import Path
from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent / "data"
SEED = 42

SMALL_CATEGORIES = {"classification", "closed_qa", "information_extraction"}
LARGE_CATEGORIES = {"brainstorming", "open_qa", "creative_writing"}


def prepare_paws(output_dir: Path) -> None:
    ds = load_dataset("google-research-datasets/paws", "labeled_final", split="test")
    positives = [row for row in ds if int(row["label"]) == 1]
    negatives = [row for row in ds if int(row["label"]) == 0]

    rng = random.Random(SEED)
    rng.shuffle(positives)
    rng.shuffle(negatives)

    selected = positives[:250] + negatives[:250]
    rng.shuffle(selected)

    records = [
        {
            "id": int(row["id"]),
            "sentence1": row["sentence1"].strip(),
            "sentence2": row["sentence2"].strip(),
            "label": int(row["label"]),
        }
        for row in selected
    ]

    out_path = output_dir / "paws_test.json"
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} PAWS test pairs to {out_path}")


def prepare_dolly(output_dir: Path) -> None:
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")

    small_rows = []
    large_rows = []
    for row in ds:
        cat = row["category"]
        if cat not in SMALL_CATEGORIES and cat not in LARGE_CATEGORIES:
            continue
        instruction = (row.get("instruction") or "").strip()
        context = (row.get("context") or "").strip()
        prompt = f"{instruction}\n\nContext:\n{context}" if context else instruction
        label = "small" if cat in SMALL_CATEGORIES else "large"
        item = {
            "prompt": prompt,
            "instruction": instruction,
            "context": context,
            "category": cat,
            "label": label,
        }
        if label == "small":
            small_rows.append(item)
        else:
            large_rows.append(item)

    rng = random.Random(SEED)
    rng.shuffle(small_rows)
    rng.shuffle(large_rows)

    total_small = len(small_rows)
    total_large = len(large_rows)
    n_small = round(2000 * total_small / (total_small + total_large))
    n_large = 2000 - n_small

    sampled_small = small_rows[:n_small]
    sampled_large = large_rows[:n_large]

    split_small = int(0.8 * len(sampled_small))
    split_large = int(0.8 * len(sampled_large))

    train_rows = sampled_small[:split_small] + sampled_large[:split_large]
    test_rows = sampled_small[split_small:] + sampled_large[split_large:]

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)

    (output_dir / "dolly_train.json").write_text(
        json.dumps(train_rows, indent=2), encoding="utf-8"
    )
    (output_dir / "dolly_test.json").write_text(
        json.dumps(test_rows, indent=2), encoding="utf-8"
    )
    print(
        f"Saved {len(train_rows)} Dolly train rows and {len(test_rows)} Dolly test rows to {output_dir}"
    )


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    prepare_paws(DATA_DIR)
    prepare_dolly(DATA_DIR)


if __name__ == "__main__":
    main()
