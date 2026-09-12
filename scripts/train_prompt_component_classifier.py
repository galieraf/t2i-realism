"""Train a transformer classifier for generated-image prompt components.

The metadata CSV must contain ``image_path`` and either ``split`` or
``base_prompt_id``. Labels can be supplied as ``label_*`` columns, or derived
from ``modifier_name`` using the component names in ``--components_json``.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

DEFAULT_COMPONENTS = [
    "detail_quality",
    "lighting",
    "photographic_style",
    "human_anatomy",
    "filename_cue",
    "photographic_imperfections",
]
IMAGE_SIZE = 384


def load_component_names(path: Path):
    if not path.exists():
        return DEFAULT_COMPONENTS
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    names = [component["name"] for component in data["components"]]
    if not names:
        raise ValueError(f"No components found in {path}.")
    return names


def read_metadata(metadata_path: Path, component_names: list[str]):
    with metadata_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        if "image_path" not in fieldnames:
            raise ValueError("Metadata CSV must contain an image_path column.")

        label_columns = [name for name in fieldnames if name.startswith("label_")]
        source = "columns"
        if label_columns:
            label_columns = [f"label_{name}" for name in component_names]
            missing = [name for name in label_columns if name not in fieldnames]
            if missing:
                raise ValueError(
                    "Metadata has label_* columns but is missing: "
                    + ", ".join(missing)
                )
        else:
            if "modifier_name" not in fieldnames:
                raise ValueError(
                    "Metadata must contain label_* columns or modifier_name "
                    "for automatic label derivation."
                )
            label_columns = [f"label_{name}" for name in component_names]
            source = "modifier_name"

        rows = []
        for row_number, row in enumerate(reader, start=2):
            if source == "modifier_name":
                modifier = (row.get("modifier_name") or "none").strip()
                if modifier in ("", "none"):
                    active = set()
                elif modifier in component_names:
                    active = {modifier}
                else:
                    raise ValueError(
                        f"Row {row_number} has unknown modifier_name {modifier!r}."
                    )
                for component, label_column in zip(component_names, label_columns):
                    row[label_column] = int(component in active)
            else:
                for label_column in label_columns:
                    try:
                        value = int(row[label_column])
                    except (TypeError, ValueError) as error:
                        raise ValueError(
                            f"Row {row_number}, {label_column!r} must be 0 or 1."
                        ) from error
                    if value not in (0, 1):
                        raise ValueError(
                            f"Row {row_number}, {label_column!r} must be 0 or 1."
                        )
                    row[label_column] = value
            rows.append(row)

    if not rows:
        raise ValueError("Metadata CSV contains no rows.")
    return rows, label_columns, source


def grouped_splits(rows, seed, train_fraction, val_fraction):
    groups = {}
    for row in rows:
        group = row.get("base_prompt_id", row.get("prompt_id"))
        if group is None:
            raise ValueError(
                "Metadata without split must contain base_prompt_id or prompt_id."
            )
        groups.setdefault(str(group), []).append(row)

    group_names = list(groups)
    random.Random(seed).shuffle(group_names)
    train_count = max(1, int(len(group_names) * train_fraction))
    val_count = max(1, int(len(group_names) * val_fraction))
    if train_count + val_count >= len(group_names):
        val_count = 1
        train_count = max(1, len(group_names) - 2)
    split_by_group = {}
    for index, group in enumerate(group_names):
        split_by_group[group] = (
            "train" if index < train_count else
            "val" if index < train_count + val_count else "test"
        )
    for row in rows:
        group = str(row.get("base_prompt_id", row.get("prompt_id")))
        row["split"] = split_by_group[group]
    return rows


def get_splits(rows, seed, train_fraction, val_fraction):
    if all(row.get("split") for row in rows):
        splits = {name: [row for row in rows if row["split"] == name]
                  for name in ("train", "val", "test")}
    else:
        rows = grouped_splits(rows, seed, train_fraction, val_fraction)
        splits = {name: [row for row in rows if row["split"] == name]
                  for name in ("train", "val", "test")}

    if any(not split for split in splits.values()):
        raise ValueError(
            "Train, val, and test must all be non-empty. "
            f"Counts: { {name: len(value) for name, value in splits.items()} }"
        )

    groups = {}
    for name, split in splits.items():
        for row in split:
            group = row.get("base_prompt_id")
            if group is not None:
                groups.setdefault(str(group), set()).add(name)
    leaked = [group for group, names in groups.items() if len(names) > 1]
    if leaked:
        raise ValueError(
            "base_prompt_id occurs in multiple splits; refusing data leakage. "
            f"Examples: {leaked[:5]}"
        )
    return splits


def validate_image_paths(rows, image_root: Path):
    missing = [str(image_root / row["image_path"]) for row in rows
               if not (image_root / row["image_path"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image paths do not exist. First missing: {missing[0]}"
        )


def limit_rows(rows, maximum, seed):
    if maximum is None:
        return rows
    selected = list(rows)
    random.Random(seed).shuffle(selected)
    return selected[:maximum]


class PromptComponentDataset(Dataset):
    def __init__(self, rows, image_root, label_columns, transform):
        self.rows = rows
        self.image_root = image_root
        self.label_columns = label_columns
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.image_root / row["image_path"]) as image:
            image = image.convert("RGB")
        return self.transform(image), torch.tensor(
            [row[column] for column in self.label_columns], dtype=torch.float32
        )


def build_transforms(horizontal_flip):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_steps = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE),
                                     interpolation=InterpolationMode.BICUBIC,
                                     antialias=True)]
    if horizontal_flip:
        train_steps.append(transforms.RandomHorizontalFlip())
    train_steps.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    evaluation = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE),
                          interpolation=InterpolationMode.BICUBIC,
                          antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return transforms.Compose(train_steps), evaluation


def build_model(backbone_name, num_labels):
    if backbone_name != "vit_b_16":
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    weights = models.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1
    backbone = models.vit_b_16(weights=weights)
    embedding_size = backbone.hidden_dim
    backbone.heads = nn.Identity()
    classifier = nn.Sequential(
        nn.LayerNorm(embedding_size), nn.Dropout(0.2), nn.Linear(embedding_size, num_labels)
    )
    return nn.Sequential(backbone, classifier)


def binary_ranking_metrics(target, scores):
    """Compute AU-ROC and EER, interpolating FPR=FNR along the empirical ROC.

    Equal scores enter the ROC together. Both metrics are undefined when
    the target contains only one class.
    """
    positives = int(target.sum())
    negatives = target.numel() - positives
    if not positives or not negatives:
        return {"auroc": None, "eer": None}

    order = torch.argsort(scores, descending=True)
    sorted_scores, sorted_target = scores[order], target[order]
    ends = torch.cat((
        torch.where(sorted_scores[:-1] != sorted_scores[1:])[0],
        torch.tensor([target.numel() - 1]),
    ))
    tp = sorted_target.to(torch.float64).cumsum(0)[ends]
    fp = (ends + 1).to(torch.float64) - tp
    tpr = torch.cat((torch.zeros(1, dtype=torch.float64), tp / positives))
    fpr = torch.cat((torch.zeros(1, dtype=torch.float64), fp / negatives))
    fnr = 1 - tpr
    difference = fpr - fnr
    right = int(torch.where(difference >= 0)[0][0])
    left = right - 1
    weight = -difference[left] / (difference[right] - difference[left])
    eer = fpr[left] + weight * (fpr[right] - fpr[left])
    return {"auroc": torch.trapz(tpr, fpr).item(), "eer": eer.item()}


def mean_defined(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def metrics(true, probabilities, label_columns, threshold=0.5):
    """Evaluate [images, components] targets and unthresholded probabilities."""
    true = true.detach().cpu()
    probabilities = probabilities.detach().cpu()
    if (true.ndim != 2 or true.shape != probabilities.shape
            or not true.shape[0] or not label_columns
            or true.shape[1] != len(label_columns)):
        raise ValueError("Expected non-empty matching [images, components] tensors and label names.")
    if not ((true == 0) | (true == 1)).all():
        raise ValueError("Targets must be binary.")
    if not torch.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Probabilities must be finite and between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    true, predicted = true.int(), (probabilities >= threshold).int()
    per_label = {}
    f1_values = []
    total_tp = total_fp = total_fn = 0
    for index, name in enumerate(label_columns):
        target, output = true[:, index], predicted[:, index]
        tp = int(((target == 1) & (output == 1)).sum())
        tn = int(((target == 0) & (output == 0)).sum())
        fp = int(((target == 0) & (output == 1)).sum())
        fn = int(((target == 1) & (output == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        balanced_accuracy = (recall + tn / (tn + fp)) / 2 if tp + fn and tn + fp else None
        per_label[name] = {"accuracy": (tp + tn) / (tp + tn + fp + fn),
                           "balanced_accuracy": balanced_accuracy,
                           "precision": precision, "recall": recall, "f1": f1,
                           **binary_ranking_metrics(target, probabilities[:, index]),
                           "support_positive": tp + fn, "support_negative": tn + fp,
                           "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                           "confusion_matrix": [[tn, fp], [fn, tp]]}
        f1_values.append(f1)
        total_tp += tp
        total_fp += fp
        total_fn += fn
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    micro_ranking = binary_ranking_metrics(true.flatten(), probabilities.flatten())
    result = {"macro_f1": sum(f1_values) / len(f1_values),
            "micro_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "micro_precision": precision, "micro_recall": recall,
            "exact_match_accuracy": (true == predicted).all(dim=1).float().mean().item(),
            "hamming_accuracy": (true == predicted).float().mean().item(),
            "macro_balanced_accuracy": mean_defined(v["balanced_accuracy"] for v in per_label.values()),
            "macro_auroc": mean_defined(v["auroc"] for v in per_label.values()),
            "micro_auroc": micro_ranking["auroc"],
            "macro_eer": mean_defined(v["eer"] for v in per_label.values()),
            "micro_eer": micro_ranking["eer"],
            "valid_binary_labels": sum(v["auroc"] is not None for v in per_label.values()),
            "threshold": threshold,
            "per_label": per_label}
    if len(label_columns) == 1:
        label_result = per_label[label_columns[0]]
        result.update({key: label_result[key] for key in
                       ("f1", "precision", "recall", "accuracy", "balanced_accuracy", "auroc", "eer")})
    return result


def run_epoch(model, loader, criterion, optimizer, device, label_columns, threshold, training):
    model.train(training)
    total_loss, total_examples, all_true, all_probabilities = 0.0, 0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        all_true.append(labels.detach().cpu())
        all_probabilities.append(torch.sigmoid(logits.detach()).cpu())
    result = metrics(torch.cat(all_true), torch.cat(all_probabilities), label_columns, threshold)
    result["loss"] = total_loss / total_examples
    return result


def save_per_label(path, result):
    rows = [{"label": name, **{key: value for key, value in values.items()
                              if key != "confusion_matrix"}}
            for name, values in result["per_label"].items()]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_evaluation(output_dir, split, result):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with (output_dir / f"{split}_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    save_per_label(output_dir / f"{split}_per_label_metrics.csv", result)

    count = len(result["per_label"])
    columns = min(3, count)
    rows = (count + columns - 1) // columns
    figure = Figure(figsize=(4 * columns, 3.8 * rows), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False).flatten()
    for axis, (name, values) in zip(axes, result["per_label"].items()):
        matrix = values["confusion_matrix"]
        maximum = max(max(row) for row in matrix)
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, maximum))
        for row in range(2):
            for column in range(2):
                value = matrix[row][column]
                axis.text(column, row, str(value), ha="center", va="center",
                          color="white" if value > maximum / 2 else "black")
        axis.set(xticks=[0, 1], yticks=[0, 1],
                 xticklabels=["Absent", "Present"], yticklabels=["Absent", "Present"],
                 xlabel="Predicted", ylabel="True", title=name.removeprefix("label_"))
    for axis in axes[count:]:
        axis.set_visible(False)
    figure.suptitle(f"{split.title()} confusion matrices (threshold={result['threshold']:g})")
    figure.savefig(output_dir / f"{split}_confusion_matrices.png", dpi=180)


def parse_args(binary=False):
    description = "Train a binary image classifier: no modifier vs one selected component." if binary else __doc__
    parser = argparse.ArgumentParser(description=description)
    if binary:
        parser.add_argument("--component", required=True,
                            help="Component name from --components-json, e.g. lighting.")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--components-json", default="data/prompts/prompt_components_v2.json")
    parser.add_argument("--backbone", choices=["vit_b_16"], default="vit_b_16")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-images", type=int)
    parser.add_argument("--max-val-images", type=int)
    parser.add_argument("--max-test-images", type=int)
    parser.add_argument("--no-horizontal-flip", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one tiny training epoch to validate the complete pipeline.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate metadata and print counts without loading ViT weights.")
    return parser.parse_args()


def configure_run(args):
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("epochs and batch_size must be positive; learning_rate must be greater than zero.")
    if not 0 <= args.threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    if args.smoke_test:
        args.epochs = 1
        args.batch_size = min(args.batch_size, 2)
        args.early_stopping_patience = 0
        args.max_train_images = 4
        args.max_val_images = 4
        args.max_test_images = 4
        args.num_workers = 0
    random.seed(args.seed)
    torch.manual_seed(args.seed)


def main():
    args = parse_args()
    configure_run(args)
    components = load_component_names(Path(args.components_json))
    rows, label_columns, label_source = read_metadata(Path(args.metadata), components)
    validate_image_paths(rows, Path(args.image_root))
    splits = get_splits(rows, args.seed, 0.70, 0.15)
    splits["train"] = limit_rows(splits["train"], args.max_train_images, args.seed)
    splits["val"] = limit_rows(splits["val"], args.max_val_images, args.seed)
    splits["test"] = limit_rows(splits["test"], args.max_test_images, args.seed)

    prevalence = {name: sum(row[name] for row in rows) for name in label_columns}
    print(f"Labels ({label_source}): {', '.join(label_columns)}")
    print("Split sizes:", {name: len(value) for name, value in splits.items()})
    print("Positive counts:", prevalence)
    if args.dry_run:
        return

    train_classifier(args, splits, components, label_columns, prevalence)


def train_classifier(args, splits, components, label_columns, prevalence, extra_config=None):
    """Shared training and reporting for multi-label and single-component runs."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_transform, eval_transform = build_transforms(not args.no_horizontal_flip)
    datasets = {name: PromptComponentDataset(split, Path(args.image_root), label_columns,
                                              train_transform if name == "train" else eval_transform)
                for name, split in splits.items()}
    loaders = {name: DataLoader(dataset, batch_size=args.batch_size,
                                shuffle=name == "train", num_workers=args.num_workers,
                                pin_memory=torch.cuda.is_available())
               for name, dataset in datasets.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.backbone, len(label_columns)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_f1, stale = -1.0, 0
    history_path = output_dir / "history.csv"
    best_path = output_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        train_result = run_epoch(model, loaders["train"], criterion, optimizer, device,
                                 label_columns, args.threshold, True)
        val_result = run_epoch(model, loaders["val"], criterion, None, device,
                               label_columns, args.threshold, False)
        if val_result["macro_f1"] > best_f1:
            best_f1, stale = val_result["macro_f1"], 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "best_val_macro_f1": best_f1, "args": vars(args),
                        "label_columns": label_columns}, best_path)
        else:
            stale += 1
        row = {"epoch": epoch}
        for split, result in (("train", train_result), ("val", val_result)):
            row.update({f"{split}_{key}": value for key, value in result.items()
                        if key != "per_label"})
        with history_path.open("w" if epoch == 1 else "a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(f"Epoch {epoch:03d} | train loss {train_result['loss']:.4f} | val macro-F1 {val_result['macro_f1']:.4f}")
        if args.early_stopping_patience and stale >= args.early_stopping_patience:
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_result = run_epoch(model, loaders["val"], criterion, None, device,
                           label_columns, args.threshold, False)
    val_result["checkpoint_epoch"] = checkpoint["epoch"]
    save_evaluation(output_dir, "val", val_result)
    test_result = run_epoch(model, loaders["test"], criterion, None, device,
                            label_columns, args.threshold, False)
    test_result["checkpoint_epoch"] = checkpoint["epoch"]
    save_evaluation(output_dir, "test", test_result)
    with (output_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump({**vars(args), "label_columns": label_columns,
                   "components": components, "positive_counts": prevalence,
                   "device": str(device), "image_size": IMAGE_SIZE,
                   **(extra_config or {})}, file, indent=2)
    print(json.dumps(test_result, indent=2))


if __name__ == "__main__":
    main()
