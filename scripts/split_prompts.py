import argparse
import json
import random
from pathlib import Path


def load_prompts(path: Path):
    with path.open("r", encoding="utf-8") as f:
        prompts = json.load(f)

    if not isinstance(prompts, list):
        raise ValueError("base_prompts.json must contain a JSON list.")

    prompt_ids = []
    for item in prompts:
        if "prompt_id" not in item:
            raise ValueError("Each prompt must contain 'prompt_id'.")
        if "base_prompt" not in item:
            raise ValueError("Each prompt must contain 'base_prompt'.")

        prompt_ids.append(item["prompt_id"])

    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("prompt_id values must be unique.")

    return prompts


def make_split(prompt_ids, train_ratio=0.70, val_ratio=0.15, seed=42):
    prompt_ids = list(prompt_ids)

    rng = random.Random(seed)
    rng.shuffle(prompt_ids)

    n_total = len(prompt_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_ids = prompt_ids[:n_train]
    val_ids = prompt_ids[n_train:n_train + n_val]
    test_ids = prompt_ids[n_train + n_val:]

    split_by_id = {}

    for prompt_id in train_ids:
        split_by_id[str(prompt_id)] = "train"

    for prompt_id in val_ids:
        split_by_id[str(prompt_id)] = "val"

    for prompt_id in test_ids:
        split_by_id[str(prompt_id)] = "test"

    return split_by_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        default="data/prompts/base_prompts.json",
        help="Path to base_prompts.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/prompts/prompt_splits.json",
        help="Path to save prompt_splits.json",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    prompts = load_prompts(input_path)
    prompt_ids = [item["prompt_id"] for item in prompts]

    split_by_id = make_split(
        prompt_ids=prompt_ids,
        train_ratio=0.70,
        val_ratio=0.15,
        seed=args.seed,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(split_by_id, f, indent=2, ensure_ascii=False)

    counts = {
        "train": sum(1 for split in split_by_id.values() if split == "train"),
        "val": sum(1 for split in split_by_id.values() if split == "val"),
        "test": sum(1 for split in split_by_id.values() if split == "test"),
    }

    print("Saved:", output_path)
    print("Split counts:")
    print(counts)


if __name__ == "__main__":
    main()
