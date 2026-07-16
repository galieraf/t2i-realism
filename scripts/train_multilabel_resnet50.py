import argparse
import csv
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


def read_metadata(metadata_path: Path):
    rows = []

    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames

        if fieldnames is None:
            raise ValueError("Metadata CSV has no header.")

        label_columns = [
            name for name in fieldnames
            if name.startswith("label_")
        ]

        if not label_columns:
            raise ValueError("No multi-label columns found. Expected columns starting with 'label_'.")

        for row in reader:
            row["prompt_id"] = int(row["prompt_id"])
            row["seed"] = int(row["seed"])

            for label_column in label_columns:
                row[label_column] = int(row[label_column])

            rows.append(row)

    return rows, label_columns


def filter_split(rows, split_name: str):
    return [row for row in rows if row["split"] == split_name]


def limit_rows(rows, max_images: int | None, seed: int):
    if max_images is None:
        return rows

    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)

    return rows[:max_images]


class PromptComponentDataset(Dataset):
    def __init__(self, rows, image_root: Path, label_columns: list[str], transform=None):
        self.rows = rows
        self.image_root = image_root
        self.label_columns = label_columns
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        image_path = self.image_root / row["image_path"]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        labels = [
            float(row[label_column])
            for label_column in self.label_columns
        ]

        labels = torch.tensor(labels, dtype=torch.float32)

        return image, labels


def build_transforms():
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return train_transform, eval_transform


def build_model(num_labels: int, freeze_backbone: bool):
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_labels)

    return model


def compute_multilabel_metrics(y_true: torch.Tensor, y_pred: torch.Tensor, label_columns: list[str]):
    y_true = y_true.int()
    y_pred = y_pred.int()

    num_labels = y_true.shape[1]

    per_label_metrics = {}
    f1_values = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    for label_idx in range(num_labels):
        label_name = label_columns[label_idx]

        true_label = y_true[:, label_idx]
        pred_label = y_pred[:, label_idx]

        tp = int(((true_label == 1) & (pred_label == 1)).sum().item())
        tn = int(((true_label == 0) & (pred_label == 0)).sum().item())
        fp = int(((true_label == 0) & (pred_label == 1)).sum().item())
        fn = int(((true_label == 1) & (pred_label == 0)).sum().item())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

        per_label_metrics[label_name] = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }

        f1_values.append(f1)

        total_tp += tp
        total_tn += tn
        total_fp += fp
        total_fn += fn

    macro_f1 = sum(f1_values) / len(f1_values)

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0

    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )

    exact_match = (y_true == y_pred).all(dim=1).float().mean().item()
    hamming_accuracy = (y_true == y_pred).float().mean().item()

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "exact_match_accuracy": exact_match,
        "hamming_accuracy": hamming_accuracy,
        "per_label": per_label_metrics,
    }


def run_epoch(model, dataloader, criterion, optimizer, device, train: bool, label_columns: list[str], threshold: float):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_examples = 0

    all_true = []
    all_pred = []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                optimizer.step()

        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= threshold).float()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

        all_true.append(labels.detach().cpu())
        all_pred.append(predictions.detach().cpu())

    average_loss = total_loss / total_examples

    y_true = torch.cat(all_true, dim=0)
    y_pred = torch.cat(all_pred, dim=0)

    metrics = compute_multilabel_metrics(
        y_true=y_true,
        y_pred=y_pred,
        label_columns=label_columns,
    )

    metrics["loss"] = average_loss

    return metrics


def save_history_row(history_path: Path, row: dict):
    file_exists = history_path.exists()

    with history_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def save_per_label_metrics(path: Path, metrics: dict):
    rows = []

    for label_name, label_metrics in metrics["per_label"].items():
        row = {"label": label_name}
        row.update(label_metrics)
        rows.append(row)

    if not rows:
        return

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metadata",
        type=str,
        default="data/generated/sd35_components_v1/metadata.csv",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default="data/generated/sd35_components_v1",
    )
    parser.add_argument(
    "--output_dir",
    type=str,
    default="outputs/resnet50_components_v1",
    )

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.5)

    parser.add_argument("--max_train_images", type=int, default=None)
    parser.add_argument("--max_val_images", type=int, default=None)
    parser.add_argument("--max_test_images", type=int, default=None)

    parser.add_argument(
        "--use_train_as_val",
        action="store_true",
        help="Use train subset as validation. Useful only for small overfit sanity checks.",
    )

    parser.add_argument(
        "--no-freeze_backbone",
        dest="freeze_backbone",
        action="store_false",
        help="Fine-tune the full backbone instead of training only the final classifier.",
    )
    parser.set_defaults(freeze_backbone=True)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    metadata_path = Path(args.metadata)
    image_root = Path(args.image_root)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    rows, label_columns = read_metadata(metadata_path)

    train_rows = filter_split(rows, "train")
    val_rows = filter_split(rows, "val")
    test_rows = filter_split(rows, "test")

    train_rows = limit_rows(train_rows, args.max_train_images, args.seed)
    val_rows = limit_rows(val_rows, args.max_val_images, args.seed)
    test_rows = limit_rows(test_rows, args.max_test_images, args.seed)

    if args.use_train_as_val:
        val_rows = train_rows

    print("Label columns:", label_columns)
    print("Train images:", len(train_rows))
    print("Val images:", len(val_rows))
    print("Test images:", len(test_rows))
    print("Backbone: resnet50")
    print("Freeze backbone:", args.freeze_backbone)

    train_transform, eval_transform = build_transforms()

    train_dataset = PromptComponentDataset(
        rows=train_rows,
        image_root=image_root,
        label_columns=label_columns,
        transform=train_transform,
    )

    val_dataset = PromptComponentDataset(
        rows=val_rows,
        image_root=image_root,
        label_columns=label_columns,
        transform=eval_transform,
    )

    test_dataset = PromptComponentDataset(
        rows=test_rows,
        image_root=image_root,
        label_columns=label_columns,
        transform=eval_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = build_model(
        num_labels=len(label_columns),
        freeze_backbone=args.freeze_backbone,
    )
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()

    trainable_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    history_path = output_dir / "history.csv"
    best_model_path = output_dir / "best_model.pt"

    best_val_macro_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=True,
            label_columns=label_columns,
            threshold=args.threshold,
        )

        val_metrics = run_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            train=False,
            label_columns=label_columns,
            threshold=args.threshold,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_micro_f1": train_metrics["micro_f1"],
            "train_exact_match_accuracy": train_metrics["exact_match_accuracy"],
            "train_hamming_accuracy": train_metrics["hamming_accuracy"],
            "val_loss": val_metrics["loss"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_micro_f1": val_metrics["micro_f1"],
            "val_exact_match_accuracy": val_metrics["exact_match_accuracy"],
            "val_hamming_accuracy": val_metrics["hamming_accuracy"],
        }

        save_history_row(history_path, row)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_metrics['loss']:.4f} | "
            f"train macro-F1 {train_metrics['macro_f1']:.4f} | "
            f"train exact {train_metrics['exact_match_accuracy']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} | "
            f"val macro-F1 {val_metrics['macro_f1']:.4f} | "
            f"val exact {val_metrics['exact_match_accuracy']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_macro_f1": best_val_macro_f1,
                    "args": vars(args),
                    "label_columns": label_columns,
                },
                best_model_path,
            )

            print(f"Saved best model to {best_model_path}")

    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = run_epoch(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        optimizer=None,
        device=device,
        train=False,
        label_columns=label_columns,
        threshold=args.threshold,
    )

    test_metrics_path = output_dir / "test_metrics.json"
    per_label_metrics_path = output_dir / "test_per_label_metrics.csv"

    with test_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    save_per_label_metrics(per_label_metrics_path, test_metrics)

    print("\nTest metrics:")
    print(json.dumps(test_metrics, indent=2))

    print(f"Saved test metrics to {test_metrics_path}")
    print(f"Saved per-label test metrics to {per_label_metrics_path}")


if __name__ == "__main__":
    main()
