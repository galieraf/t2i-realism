"""Train on images with no modifier (0) or only --component (1).

Other components and combinations are excluded. Original splits are retained;
without split values, base-prompt groups are split before filtering. Complete
baseline/component pairs are required, including matching seeds when supplied.
"""
import csv
import random
from pathlib import Path

if __package__:
    from . import train_prompt_component_classifier as shared
else:
    import train_prompt_component_classifier as shared


def select_pairs(rows, label_columns, component, split):
    """Keep only all-zero labels or the selected component alone, in pairs."""
    selected_label = f"label_{component}"
    pairs = {}
    for row in rows:
        unknown = [name for name in row if name.startswith("label_") and name not in label_columns]
        if unknown:
            raise ValueError(f"Unrecognized label columns: {unknown}. Update --components-json.")
        if any(row[name] for name in label_columns if name != selected_label):
            continue
        if "modifier_name" in row:
            expected = component if row[selected_label] else "none"
            actual = (row["modifier_name"] or "none").strip() or "none"
            if actual != expected:
                raise ValueError(f"modifier_name and labels disagree for {row['image_path']!r}.")
        key = (str(row["base_prompt_id"]), row.get("seed", ""), row.get("model", ""))
        pair = pairs.setdefault(key, {})
        target = row[selected_label]
        if target in pair:
            raise ValueError(f"Duplicate class {target} for pair {key} in {split}.")
        pair[target] = row
    if not pairs:
        raise ValueError(f"No baseline/{component} pairs in {split}.")
    incomplete = [key for key, pair in pairs.items() if len(pair) != 2]
    if incomplete:
        raise ValueError(
            f"Incomplete baseline/{component} pairs in {split}: {incomplete[:5]}. "
            "Each base prompt must have both variants with matching seed/model."
        )
    return [[pair[0], pair[1]] for pair in pairs.values()]


def prepare_binary_splits(args, components):
    if args.component not in components:
        raise ValueError(f"Unknown component {args.component!r}. Choose from: {', '.join(components)}")
    rows, label_columns, source = shared.read_metadata(Path(args.metadata), components)
    if any(not str(row.get("base_prompt_id") or "").strip() for row in rows):
        raise ValueError("Binary metadata must contain a non-empty base_prompt_id for every row.")
    assigned = [bool(row.get("split")) for row in rows]
    if any(assigned) and not all(assigned):
        raise ValueError("Supply split for every row or omit it for every row.")
    if all(assigned) and any(row["split"] not in ("train", "val", "test") for row in rows):
        raise ValueError("split values must be train, val, or test.")
    # Match the multi-label run's group allocation even when some groups have
    # only excluded modifiers. Never re-split the filtered subset.
    full_splits = shared.get_splits(rows, args.seed, 0.70, 0.15)
    splits, counts = {}, {}
    selected_label = f"label_{args.component}"
    for split, split_rows in full_splits.items():
        pairs = select_pairs(split_rows, label_columns, args.component, split)
        available_pairs = len(pairs)
        maximum = getattr(args, f"max_{split}_images")
        if maximum is not None:
            if maximum < 2:
                raise ValueError("Binary --max-*-images must be at least 2 to keep both classes.")
            random.Random(args.seed).shuffle(pairs)
            pairs = pairs[:maximum // 2]
        splits[split] = [row for pair in pairs for row in pair]
        counts[split] = {"negative": len(pairs), "positive": len(pairs),
                         "available_pairs": available_pairs,
                         "excluded_other_modifiers": len(split_rows) - 2 * available_pairs}
    return splits, [selected_label], source, counts


def save_selected_metadata(output_dir, splits):
    rows = [row for split_rows in splits.values() for row in split_rows]
    with (output_dir / "selected_metadata.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = shared.parse_args(binary=True)
    shared.configure_run(args)
    components = shared.load_component_names(Path(args.components_json))
    splits, label_columns, label_source, counts = prepare_binary_splits(args, components)
    selected_rows = [row for split_rows in splits.values() for row in split_rows]
    shared.validate_image_paths(selected_rows, Path(args.image_root))
    print(f"Binary labels ({label_source}): 0=none, 1={args.component}")
    print("Split class counts:", counts)
    if args.dry_run:
        return
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_selected_metadata(output_dir, splits)
    prevalence = {label_columns[0]: sum(row[label_columns[0]] for row in selected_rows)}
    shared.train_classifier(
        args, splits, components, label_columns, prevalence,
        extra_config={"task": "binary_component", "negative_class": "none",
                      "positive_class": args.component, "split_class_counts": counts},
    )


if __name__ == "__main__":
    main()
