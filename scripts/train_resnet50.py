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
        for row in reader:
            row["prompt_id"] = int(row["prompt_id"])
            row["seed"] = int(row["seed"])
            row["label"] = int(row["label"])
            rows.append(row)

    return rows


def filter_split(rows, split_name: str):
    return [row for row in rows if row["split"] == split_name]


def balanced_limit(rows, max_images: int | None, seed: int):
    if max_images is None:
        return rows

    rng = random.Random(seed)

    label_0 = [row for row in rows if row["label"] == 0]
    label_1 = [row for row in rows if row["label"] == 1]

    rng.shuffle(label_0)
    rng.shuffle(label_1)

    half = max_images // 2

    selected = label_0[:half] + label_1[:half]

    if max_images % 2 == 1:
        remaining = label_0[half:] + label_1[half:]
        rng.shuffle(remaining)
        selected += remaining[:1]

    rng.shuffle(selected)
    return selected


class NegativePromptDataset(Dataset):
    def __init__(self, rows, image_root: Path, transform=None):
        self.rows = rows
        self.image_root = image_root
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        image_path = self.image_root / row["image_path"]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(row["label"], dtype=torch.long)

        return image, label


def build_transforms(image_size: int):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return train_transform, eval_transform


def build_model(freeze_backbone: bool):
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 2)

    return model


def build_optimizer(model, args):
    if args.freeze_backbone:
        head_lr = (
            args.learning_rate
            if args.learning_rate is not None
            else args.head_learning_rate
        )
        parameter_groups = [
            {
                "params": model.fc.parameters(),
                "lr": head_lr,
                "name": "head",
            },
        ]
    elif args.learning_rate is not None:
        parameter_groups = [
            {
                "params": model.parameters(),
                "lr": args.learning_rate,
                "name": "full_model",
            },
        ]
    else:
        parameter_groups = [
            {
                "params": (
                    list(model.conv1.parameters())
                    + list(model.bn1.parameters())
                    + list(model.layer1.parameters())
                    + list(model.layer2.parameters())
                ),
                "lr": args.early_learning_rate,
                "name": "early_backbone",
            },
            {
                "params": (
                    list(model.layer3.parameters())
                    + list(model.layer4.parameters())
                ),
                "lr": args.late_learning_rate,
                "name": "late_backbone",
            },
            {
                "params": model.fc.parameters(),
                "lr": args.head_learning_rate,
                "name": "head",
            },
        ]

    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=args.weight_decay,
    )

    return optimizer


def binary_roc_auc(y_true, y_score):
    positive_count = sum(label == 1 for label in y_true)
    negative_count = sum(label == 0 for label in y_true)

    if positive_count == 0 or negative_count == 0:
        return None

    ranked_examples = sorted(
        zip(y_score, y_true),
        key=lambda example: example[0],
    )

    positive_rank_sum = 0.0
    start = 0

    while start < len(ranked_examples):
        end = start + 1

        while (
            end < len(ranked_examples)
            and ranked_examples[end][0] == ranked_examples[start][0]
        ):
            end += 1

        average_rank = ((start + 1) + end) / 2.0
        positives_in_tie = sum(
            label == 1 for _, label in ranked_examples[start:end]
        )
        positive_rank_sum += average_rank * positives_in_tie
        start = end

    return (
        positive_rank_sum
        - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)


def compute_metrics(y_true, y_pred, y_score):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total > 0 else 0.0

    precision_pos = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_pos = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_pos = (
        2 * precision_pos * recall_pos / (precision_pos + recall_pos)
        if (precision_pos + recall_pos) > 0
        else 0.0
    )

    precision_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    recall_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_neg = (
        2 * precision_neg * recall_neg / (precision_neg + recall_neg)
        if (precision_neg + recall_neg) > 0
        else 0.0
    )

    macro_f1 = (f1_pos + f1_neg) / 2
    roc_auc = binary_roc_auc(y_true, y_score)

    return {
        "accuracy": accuracy,
        "precision_pos": precision_pos,
        "recall_pos": recall_pos,
        "f1_pos": f1_pos,
        "f1_neg": f1_neg,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def run_epoch(model, dataloader, criterion, optimizer, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_examples = 0

    y_true = []
    y_pred = []
    y_score = []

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

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

        preds = torch.argmax(logits, dim=1)
        positive_probabilities = torch.softmax(logits, dim=1)[:, 1]

        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())
        y_score.extend(positive_probabilities.detach().cpu().tolist())

    average_loss = total_loss / total_examples
    metrics = compute_metrics(y_true, y_pred, y_score)
    metrics["loss"] = average_loss

    return metrics


def save_history_row(history_path: Path, row: dict):
    file_exists = history_path.exists()

    with history_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metadata",
        type=str,
        default="data/generated/sd35_negative_v1/metadata.csv",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default="data/generated/sd35_negative_v1",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/resnet50_negative_v1",
    )

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--image_size",
        type=int,
        default=384,
        help="Square input resolution. The full image is resized without cropping.",
    )
    parser.add_argument(
        "--early_learning_rate",
        type=float,
        default=3e-6,
        help="LR for conv1, bn1, layer1 and layer2 during full fine-tuning.",
    )
    parser.add_argument(
        "--late_learning_rate",
        type=float,
        default=1e-5,
        help="LR for layer3 and layer4 during full fine-tuning.",
    )
    parser.add_argument(
        "--head_learning_rate",
        type=float,
        default=1e-4,
        help="LR for the final classification head.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help=(
            "Optional compatibility argument that overrides all differential "
            "learning rates with one LR."
        ),
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=5,
        help=(
            "Stop after this many epochs without an improvement in validation "
            "macro-F1. Set to 0 to disable early stopping."
        ),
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
        help="Use train subset as validation. Useful only for small overfit sanity checks.",
    )

    parser.add_argument(
        "--no-freeze_backbone",
        dest="freeze_backbone",
        action="store_false",
        help="Fine-tune the full ResNet50 instead of training only the final classifier.",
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

    rows = read_metadata(metadata_path)

    train_rows = filter_split(rows, "train")
    val_rows = filter_split(rows, "val")
    test_rows = filter_split(rows, "test")

    train_rows = balanced_limit(train_rows, args.max_train_images, args.seed)
    val_rows = balanced_limit(val_rows, args.max_val_images, args.seed)
    test_rows = balanced_limit(test_rows, args.max_test_images, args.seed)

    if args.use_train_as_val:
        val_rows = train_rows

    print("Train images:", len(train_rows))
    print("Val images:", len(val_rows))
    print("Test images:", len(test_rows))
    print("Freeze backbone:", args.freeze_backbone)
    print("Input resolution:", f"{args.image_size}x{args.image_size}")
    print("Early stopping patience:", args.early_stopping_patience)

    train_transform, eval_transform = build_transforms(args.image_size)

    train_dataset = NegativePromptDataset(
        rows=train_rows,
        image_root=image_root,
        transform=train_transform,
    )

    val_dataset = NegativePromptDataset(
        rows=val_rows,
        image_root=image_root,
        transform=eval_transform,
    )

    test_dataset = NegativePromptDataset(
        rows=test_rows,
        image_root=image_root,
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

    model = build_model(freeze_backbone=args.freeze_backbone)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(model, args)

    print("Optimizer parameter groups:")
    for group in optimizer.param_groups:
        print(f"  {group['name']}: lr={group['lr']:.2e}")

    history_path = output_dir / "history.csv"
    best_model_path = output_dir / "best_model.pt"

    best_val_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=True,
        )

        val_metrics = run_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            train=False,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_roc_auc": train_metrics["roc_auc"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_f1_pos": val_metrics["f1_pos"],
            "val_tp": val_metrics["tp"],
            "val_tn": val_metrics["tn"],
            "val_fp": val_metrics["fp"],
            "val_fn": val_metrics["fn"],
            "epochs_without_improvement": epochs_without_improvement,
        }

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_metrics['loss']:.4f} | "
            f"train acc {train_metrics['accuracy']:.4f} | "
            f"train macro-F1 {train_metrics['macro_f1']:.4f} | "
            f"train ROC-AUC {train_metrics['roc_auc']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} | "
            f"val acc {val_metrics['accuracy']:.4f} | "
            f"val macro-F1 {val_metrics['macro_f1']:.4f} | "
            f"val ROC-AUC {val_metrics['roc_auc']:.4f}"
        )

        improvement = val_metrics["macro_f1"] - best_val_f1

        if improvement > args.early_stopping_min_delta:
            best_val_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_macro_f1": best_val_f1,
                    "args": vars(args),
                },
                best_model_path,
            )

            print(f"Saved best model to {best_model_path}")
        else:
            epochs_without_improvement += 1

        row["epochs_without_improvement"] = epochs_without_improvement
        save_history_row(history_path, row)

        if (
            args.early_stopping_patience > 0
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(
                "Early stopping: validation macro-F1 did not improve by more "
                f"than {args.early_stopping_min_delta:g} for "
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
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        optimizer=None,
        device=device,
        train=False,
    )

    test_metrics_path = output_dir / "test_metrics.json"

    with test_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    print("\nTest metrics:")
    print(json.dumps(test_metrics, indent=2))
    print(f"Saved test metrics to {test_metrics_path}")


if __name__ == "__main__":
    main()