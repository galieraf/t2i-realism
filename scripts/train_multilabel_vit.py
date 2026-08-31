"""Train a pretrained Vision Transformer for multi-label classification.

The metadata CSV must contain ``image_path`` and ``split`` columns, plus one
or more binary target columns whose names start with ``label_``.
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


MODEL_DEFAULT_IMAGE_SIZES = {
    "dinov2_vitb14": 518,
    "vit_b_16": 384,
}


def read_metadata(metadata_path: Path):
    rows = []

    with metadata_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames

        if fieldnames is None:
            raise ValueError("Metadata CSV has no header.")

        required_columns = {"image_path", "split"}
        missing_columns = required_columns.difference(fieldnames)
        if missing_columns:
            raise ValueError(
                "Metadata CSV is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        label_columns = [
            name for name in fieldnames if name.startswith("label_")
        ]
        if not label_columns:
            raise ValueError(
                "No multi-label columns found; expected at least one column "
                "whose name starts with 'label_'."
            )

        for row_number, row in enumerate(reader, start=2):
            for label_column in label_columns:
                try:
                    value = int(row[label_column])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Row {row_number}, column {label_column!r} must be "
                        "0 or 1."
                    ) from error

                if value not in (0, 1):
                    raise ValueError(
                        f"Row {row_number}, column {label_column!r} must be "
                        f"0 or 1; received {value}."
                    )
                row[label_column] = value

            rows.append(row)

    return rows, label_columns


def filter_split(rows, split_name: str):
    return [row for row in rows if row["split"] == split_name]


def limit_rows(rows, max_images: int | None, seed: int):
    if max_images is None:
        return rows

    rng = random.Random(seed)
    selected_rows = list(rows)
    rng.shuffle(selected_rows)
    return selected_rows[:max_images]


def validate_splits(train_rows, val_rows, test_rows):
    empty_splits = [
        name
        for name, rows in (
            ("train", train_rows),
            ("val", val_rows),
            ("test", test_rows),
        )
        if not rows
    ]
    if empty_splits:
        raise ValueError(
            "The following dataset splits are empty: "
            + ", ".join(empty_splits)
            + ". Check the split column and --max_*_images arguments."
        )


class PromptComponentDataset(Dataset):
    def __init__(
        self,
        rows,
        image_root: Path,
        label_columns: list[str],
        transform=None,
    ):
        self.rows = rows
        self.image_root = image_root
        self.label_columns = label_columns
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = self.image_root / row["image_path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        labels = torch.tensor(
            [row[label_column] for label_column in self.label_columns],
            dtype=torch.float32,
        )
        return image, labels


def resolve_image_size(model_name: str, requested_size: int | None):
    if requested_size is None:
        return MODEL_DEFAULT_IMAGE_SIZES[model_name]

    if requested_size < 1:
        raise ValueError("--image_size must be at least 1.")

    if model_name == "dinov2_vitb14" and requested_size % 14 != 0:
        raise ValueError(
            "DINOv2 ViT-B/14 requires --image_size to be divisible by 14. "
            "Examples: 518, 448, 392, 336, 280, or 224."
        )

    if model_name == "vit_b_16" and requested_size != 384:
        raise ValueError(
            "The selected torchvision ViT-B/16 SWAG weights require a fixed "
            "384x384 input. Omit --image_size or set it to 384."
        )

    return requested_size


def build_transforms(image_size: int):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    return train_transform, eval_transform


def set_requires_grad(module: nn.Module, requires_grad: bool):
    for parameter in module.parameters():
        parameter.requires_grad = requires_grad


class TransformerMultilabelClassifier(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        classifier: nn.Module,
        model_name: str,
        trainable_backbone_modules,
        full_backbone_trainable: bool,
    ):
        super().__init__()
        self.backbone = backbone
        self.classifier = classifier
        self.model_name = model_name
        self.trainable_backbone_modules = list(trainable_backbone_modules)
        self.full_backbone_trainable = full_backbone_trainable

    def train(self, mode: bool = True):
        super().train(mode)

        if mode and not self.full_backbone_trainable:
            # Frozen modules stay deterministic while selected final blocks and
            # the new classification head remain in training mode.
            self.backbone.eval()
            for module in self.trainable_backbone_modules:
                module.train(True)
            self.classifier.train(True)

        return self

    def forward(self, images):
        if self.model_name == "dinov2_vitb14":
            features = self.backbone.forward_features(images)
            cls_token = features["x_norm_clstoken"]
            mean_patch_token = features["x_norm_patchtokens"].mean(dim=1)
            embedding = torch.cat([cls_token, mean_patch_token], dim=1)
        else:
            embedding = self.backbone(images)

        return self.classifier(embedding)


def get_transformer_parts(backbone: nn.Module, model_name: str):
    if model_name == "dinov2_vitb14":
        blocks = list(backbone.blocks)
        final_norm = backbone.norm
    else:
        blocks = list(backbone.encoder.layers.children())
        final_norm = backbone.encoder.ln

    return blocks, final_norm


def build_model(model_name: str, num_labels: int, trainable_blocks: int):
    if model_name == "dinov2_vitb14":
        backbone = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vitb14",
        )
        embedding_dim = 2 * backbone.embed_dim
    elif model_name == "vit_b_16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1
        backbone = models.vit_b_16(weights=weights)
        embedding_dim = backbone.hidden_dim
        backbone.heads = nn.Identity()
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    blocks, final_norm = get_transformer_parts(backbone, model_name)
    block_count = len(blocks)
    if trainable_blocks < -1 or trainable_blocks > block_count:
        raise ValueError(
            f"--trainable_blocks must be -1 or between 0 and {block_count}; "
            f"received {trainable_blocks}."
        )

    set_requires_grad(backbone, False)
    trainable_backbone_modules = []
    full_backbone_trainable = trainable_blocks == -1

    if full_backbone_trainable:
        set_requires_grad(backbone, True)
        trainable_backbone_modules = [backbone]
    elif trainable_blocks > 0:
        for block in blocks[-trainable_blocks:]:
            set_requires_grad(block, True)
            trainable_backbone_modules.append(block)

        set_requires_grad(final_norm, True)
        trainable_backbone_modules.append(final_norm)

    classifier = nn.Sequential(
        nn.LayerNorm(embedding_dim),
        nn.Dropout(p=0.2),
        nn.Linear(embedding_dim, num_labels),
    )
    model = TransformerMultilabelClassifier(
        backbone=backbone,
        classifier=classifier,
        model_name=model_name,
        trainable_backbone_modules=trainable_backbone_modules,
        full_backbone_trainable=full_backbone_trainable,
    )
    return model, block_count


def build_optimizer(model, args):
    backbone_parameters = [
        parameter
        for parameter in model.backbone.parameters()
        if parameter.requires_grad
    ]

    if args.learning_rate is not None:
        parameter_groups = [
            {
                "params": backbone_parameters
                + list(model.classifier.parameters()),
                "lr": args.learning_rate,
                "name": "all_trainable_parameters",
            }
        ]
    else:
        parameter_groups = []
        if backbone_parameters:
            parameter_groups.append(
                {
                    "params": backbone_parameters,
                    "lr": args.backbone_learning_rate,
                    "name": "trainable_backbone",
                }
            )
        parameter_groups.append(
            {
                "params": model.classifier.parameters(),
                "lr": args.head_learning_rate,
                "name": "classification_head",
            }
        )

    return torch.optim.AdamW(
        parameter_groups,
        weight_decay=args.weight_decay,
    )


def compute_multilabel_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    label_columns: list[str],
):
    y_true = y_true.int()
    y_pred = y_pred.int()

    per_label_metrics = {}
    f1_values = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for label_index, label_name in enumerate(label_columns):
        true_label = y_true[:, label_index]
        pred_label = y_pred[:, label_index]

        tp = int(((true_label == 1) & (pred_label == 1)).sum().item())
        tn = int(((true_label == 0) & (pred_label == 0)).sum().item())
        fp = int(((true_label == 0) & (pred_label == 1)).sum().item())
        fn = int(((true_label == 1) & (pred_label == 0)).sum().item())

        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total > 0 else 0.0

        per_label_metrics[label_name] = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support_positive": tp + fn,
            "support_negative": tn + fp,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }
        f1_values.append(f1)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    macro_f1 = sum(f1_values) / len(f1_values)
    micro_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )
    micro_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0.0
    )
    micro_f1 = (
        2 * micro_precision * micro_recall
        / (micro_precision + micro_recall)
        if micro_precision + micro_recall > 0
        else 0.0
    )

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "exact_match_accuracy": (
            (y_true == y_pred).all(dim=1).float().mean().item()
        ),
        "hamming_accuracy": (y_true == y_pred).float().mean().item(),
        "per_label": per_label_metrics,
    }


def run_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    train: bool,
    label_columns: list[str],
    threshold: float,
):
    model.train(train)
    total_loss = 0.0
    total_examples = 0
    all_true = []
    all_pred = []

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                optimizer.step()

        predictions = (torch.sigmoid(logits) >= threshold).float()
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        all_true.append(labels.detach().cpu())
        all_pred.append(predictions.detach().cpu())

    metrics = compute_multilabel_metrics(
        y_true=torch.cat(all_true, dim=0),
        y_pred=torch.cat(all_pred, dim=0),
        label_columns=label_columns,
    )
    metrics["loss"] = total_loss / total_examples
    return metrics


def save_history_row(history_path: Path, row: dict):
    file_exists = history_path.exists()
    with history_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_per_label_metrics(path: Path, metrics: dict):
    rows = []
    for label_name, label_metrics in metrics["per_label"].items():
        rows.append({"label": label_name, **label_metrics})

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train DINOv2 ViT-B/14 or torchvision ViT-B/16 to predict all "
            "label_* columns in a metadata CSV."
        )
    )
    parser.add_argument(
        "--metadata",
        default="data/generated/sd35_components_v1/metadata.csv",
        help="CSV containing image_path, split, and binary label_* columns.",
    )
    parser.add_argument(
        "--image_root",
        default="data/generated/sd35_components_v1",
        help="Directory relative to which image_path values are resolved.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Defaults to outputs/<model>_multilabel_components_v1.",
    )
    parser.add_argument(
        "--model",
        choices=["dinov2_vitb14", "vit_b_16"],
        default="dinov2_vitb14",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--image_size",
        type=int,
        default=None,
        help="Defaults to 518 for DINOv2 and 384 for ViT-B/16.",
    )
    parser.add_argument(
        "--trainable_blocks",
        type=int,
        default=0,
        help=(
            "Final transformer blocks to fine-tune. 0 trains only the new "
            "head; -1 fine-tunes the complete backbone."
        ),
    )
    parser.add_argument(
        "--backbone_learning_rate",
        type=float,
        default=1e-6,
        help="Learning rate for unfrozen transformer parameters.",
    )
    parser.add_argument(
        "--head_learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate for the new multi-label head.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="If set, replaces both learning rates with one common value.",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Sigmoid probability cutoff used to turn each label on or off.",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=5,
        help="Stop after this many non-improving epochs; 0 disables it.",
    )
    parser.add_argument(
        "--early_stopping_min_delta",
        type=float,
        default=0.0,
        help="Minimum validation macro-F1 increase that resets patience.",
    )
    parser.add_argument("--max_train_images", type=int, default=None)
    parser.add_argument("--max_val_images", type=int, default=None)
    parser.add_argument("--max_test_images", type=int, default=None)
    parser.add_argument(
        "--use_train_as_val",
        action="store_true",
        help="Use the train subset as validation for an overfit sanity check.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def validate_args(args):
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be at least 1.")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1.")
    if args.early_stopping_patience < 0:
        raise ValueError("--early_stopping_patience cannot be negative.")
    if args.early_stopping_min_delta < 0:
        raise ValueError("--early_stopping_min_delta cannot be negative.")
    if args.num_workers < 0:
        raise ValueError("--num_workers cannot be negative.")
    if args.weight_decay < 0:
        raise ValueError("--weight_decay cannot be negative.")
    learning_rates = {
        "backbone_learning_rate": args.backbone_learning_rate,
        "head_learning_rate": args.head_learning_rate,
    }
    if args.learning_rate is not None:
        learning_rates["learning_rate"] = args.learning_rate
    for name, value in learning_rates.items():
        if value <= 0:
            raise ValueError(f"--{name} must be greater than 0.")
    for name in (
        "max_train_images",
        "max_val_images",
        "max_test_images",
    ):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"--{name} must be at least 1 when provided.")


def main():
    args = parse_args()
    validate_args(args)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    image_size = resolve_image_size(args.model, args.image_size)
    metadata_path = Path(args.metadata)
    image_root = Path(args.image_root)
    output_dir = Path(
        args.output_dir
        or f"outputs/{args.model}_multilabel_components_v1"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, label_columns = read_metadata(metadata_path)
    train_rows = limit_rows(
        filter_split(rows, "train"), args.max_train_images, args.seed
    )
    val_rows = limit_rows(
        filter_split(rows, "val"), args.max_val_images, args.seed
    )
    test_rows = limit_rows(
        filter_split(rows, "test"), args.max_test_images, args.seed
    )
    if args.use_train_as_val:
        val_rows = train_rows
    validate_splits(train_rows, val_rows, test_rows)

    print("Device:", device)
    print("Model:", args.model)
    print("Labels:", label_columns)
    print("Train images:", len(train_rows))
    print("Val images:", len(val_rows))
    print("Test images:", len(test_rows))
    print("Input resolution:", f"{image_size}x{image_size}")
    print("Requested trainable transformer blocks:", args.trainable_blocks)

    train_transform, eval_transform = build_transforms(image_size)
    datasets = {
        "train": PromptComponentDataset(
            train_rows, image_root, label_columns, train_transform
        ),
        "val": PromptComponentDataset(
            val_rows, image_root, label_columns, eval_transform
        ),
        "test": PromptComponentDataset(
            test_rows, image_root, label_columns, eval_transform
        ),
    }
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model, block_count = build_model(
        model_name=args.model,
        num_labels=len(label_columns),
        trainable_blocks=args.trainable_blocks,
    )
    model = model.to(device)
    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total_parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    print("Transformer blocks:", block_count)
    print(
        "Trainable parameters:",
        f"{trainable_parameter_count:,} / {total_parameter_count:,}",
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, args)
    print("Optimizer parameter groups:")
    for group in optimizer.param_groups:
        print(f"  {group['name']}: lr={group['lr']:.2e}")

    history_path = output_dir / "history.csv"
    best_model_path = output_dir / "best_model.pt"
    best_val_macro_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            True,
            label_columns,
            args.threshold,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            False,
            label_columns,
            args.threshold,
        )

        improvement = val_metrics["macro_f1"] - best_val_macro_f1
        if (
            best_val_macro_f1 < 0
            or improvement > args.early_stopping_min_delta
        ):
            best_val_macro_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_macro_f1": best_val_macro_f1,
                    "args": vars(args),
                    "label_columns": label_columns,
                    "resolved_image_size": image_size,
                },
                best_model_path,
            )
            print(f"Saved best model to {best_model_path}")
        else:
            epochs_without_improvement += 1

        history_row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_micro_f1": train_metrics["micro_f1"],
            "train_exact_match_accuracy": train_metrics[
                "exact_match_accuracy"
            ],
            "train_hamming_accuracy": train_metrics["hamming_accuracy"],
            "val_loss": val_metrics["loss"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_micro_f1": val_metrics["micro_f1"],
            "val_exact_match_accuracy": val_metrics[
                "exact_match_accuracy"
            ],
            "val_hamming_accuracy": val_metrics["hamming_accuracy"],
            "epochs_without_improvement": epochs_without_improvement,
        }
        save_history_row(history_path, history_row)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_metrics['loss']:.4f} | "
            f"train macro-F1 {train_metrics['macro_f1']:.4f} | "
            f"train exact {train_metrics['exact_match_accuracy']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} | "
            f"val macro-F1 {val_metrics['macro_f1']:.4f} | "
            f"val exact {val_metrics['exact_match_accuracy']:.4f}"
        )

        if (
            args.early_stopping_patience > 0
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(
                "Early stopping: validation macro-F1 did not improve by "
                f"more than {args.early_stopping_min_delta:g} for "
                f"{args.early_stopping_patience} consecutive epochs."
            )
            break

    checkpoint = torch.load(
        best_model_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = run_epoch(
        model,
        test_loader,
        criterion,
        None,
        device,
        False,
        label_columns,
        args.threshold,
    )

    test_metrics_path = output_dir / "test_metrics.json"
    per_label_metrics_path = output_dir / "test_per_label_metrics.csv"
    with test_metrics_path.open("w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=2)
    save_per_label_metrics(per_label_metrics_path, test_metrics)

    print("\nTest metrics:")
    print(json.dumps(test_metrics, indent=2))
    print(f"Saved test metrics to {test_metrics_path}")
    print(f"Saved per-label metrics to {per_label_metrics_path}")


if __name__ == "__main__":
    main()
