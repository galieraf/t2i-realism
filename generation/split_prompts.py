from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load_prompts(path: Path, group_field: str | None = None):
    with path.open("r", encoding="utf-8") as f:
        prompts = json.load(f)

    if not isinstance(prompts, list):
        raise ValueError("The prompt file must contain a JSON list.")

    prompt_ids = []
    for item in prompts:
        if "prompt_id" not in item:
            raise ValueError("Each prompt must contain 'prompt_id'.")
        if group_field is not None and group_field not in item:
            raise ValueError(f"Each prompt must contain {group_field!r}.")

        prompt_ids.append(item["prompt_id"])

    normalized_prompt_ids = [str(prompt_id) for prompt_id in prompt_ids]
    if len(normalized_prompt_ids) != len(set(normalized_prompt_ids)):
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


def make_grouped_split(
    prompts, group_field, train_ratio=0.70, val_ratio=0.15, seed=42
):
    """Split groups first, then assign every prompt in a group to that split."""
    group_ids = []
    seen_group_ids = set()

    for item in prompts:
        group_id = item[group_field]
        try:
            is_new = group_id not in seen_group_ids
        except TypeError as error:
            raise ValueError(f"Values in {group_field!r} must be scalar.") from error

        if is_new:
            seen_group_ids.add(group_id)
            group_ids.append(group_id)

    split_by_group = make_split(
        group_ids,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    return {
        str(item["prompt_id"]): split_by_group[str(item[group_field])]
        for item in prompts
    }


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
    parser.add_argument(
        "--group-field",
        type=str,
        default=None,
        help=(
            "Optional field used to keep related prompts in the same split, "
            "for example base_prompt_id."
        ),
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    prompts = load_prompts(input_path, group_field=args.group_field)
    prompt_ids = [item["prompt_id"] for item in prompts]

    if args.group_field is None:
        split_by_id = make_split(
            prompt_ids=prompt_ids,
            train_ratio=0.70,
            val_ratio=0.15,
            seed=args.seed,
        )
    else:
        split_by_id = make_grouped_split(
            prompts=prompts,
            group_field=args.group_field,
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
    if args.group_field is not None:
        group_counts = {
            split: len(
                {
                    item[args.group_field]
                    for item in prompts
                    if split_by_id[str(item["prompt_id"])] == split
                }
            )
            for split in ("train", "val", "test")
        }
        print(f"Grouped by: {args.group_field}")
        print("Group counts:")
        print(group_counts)


if __name__ == "__main__":
    main()
