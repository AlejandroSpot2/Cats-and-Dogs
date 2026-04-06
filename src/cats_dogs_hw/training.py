from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
)
from tqdm.auto import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_MEAN = (0.5, 0.5, 0.5)
DEFAULT_STD = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class TrainingArtifacts:
    history: dict[str, list[float]]
    best_epoch: int
    best_val_accuracy: float


class CatsDogsManifestDataset(Dataset):
    def __init__(
        self,
        manifest_df: pd.DataFrame,
        class_names: Iterable[str],
        split: str,
        transform: transforms.Compose | None = None,
        max_samples: int | None = None,
    ) -> None:
        valid_rows = manifest_df.loc[
            (manifest_df["status"] == "ok") & (manifest_df["split"] == split)
        ].copy()
        if max_samples is not None:
            valid_rows = valid_rows.head(max_samples)
        self.data = valid_rows.reset_index(drop=True)
        self.transform = transform
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.data.iloc[index]
        image_path = Path(row["clean_path"])
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)

        label = self.class_to_idx[row["label"]]
        return image, label, str(image_path)


class ImagePathDataset(Dataset):
    def __init__(
        self,
        image_paths: Iterable[str | Path],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.image_paths = [str(Path(path)) for path in image_paths]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        return image, image_path


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_normalization_stats(pretrained: bool = True) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if pretrained:
        return IMAGENET_MEAN, IMAGENET_STD
    return DEFAULT_MEAN, DEFAULT_STD


def build_transforms(
    image_size: tuple[int, int] = (224, 224),
    pretrained: bool = True,
) -> tuple[transforms.Compose, transforms.Compose]:
    mean, std = get_normalization_stats(pretrained=pretrained)

    train_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, val_transform


def build_dataloaders(
    split_manifest: pd.DataFrame,
    class_names: Iterable[str],
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    num_workers: int = 0,
    pretrained: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    train_transform, val_transform = build_transforms(
        image_size=image_size,
        pretrained=pretrained,
    )

    train_dataset = CatsDogsManifestDataset(
        split_manifest,
        class_names=class_names,
        split="train",
        transform=train_transform,
        max_samples=max_train_samples,
    )
    val_dataset = CatsDogsManifestDataset(
        split_manifest,
        class_names=class_names,
        split="val",
        transform=val_transform,
        max_samples=max_val_samples,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def discover_inference_paths(folder_path: Path) -> list[Path]:
    folder_path = Path(folder_path)
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder_path}")

    image_paths = sorted(
        path for path in folder_path.rglob("*") if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No image files were found under: {folder_path}")
    return image_paths


def build_inference_loader(
    folder_path: Path,
    image_size: tuple[int, int] = (224, 224),
    pretrained: bool = True,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[DataLoader, list[str]]:
    image_paths = discover_inference_paths(folder_path)
    _, inference_transform = build_transforms(
        image_size=image_size,
        pretrained=pretrained,
    )
    dataset = ImagePathDataset(image_paths=image_paths, transform=inference_transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, [str(path) for path in image_paths]


def _configure_trainable_parameters(
    model: nn.Module,
    trainable_prefixes: tuple[str, ...],
    freeze_backbone: bool,
) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad = True
        if freeze_backbone and not any(name.startswith(prefix) for prefix in trainable_prefixes):
            parameter.requires_grad = False


def get_model(
    model_name: str,
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    model_name = model_name.casefold()

    if model_name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        _configure_trainable_parameters(model, trainable_prefixes=("fc.",), freeze_backbone=freeze_backbone)
        return model

    if model_name == "resnet34":
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        model = models.resnet34(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        _configure_trainable_parameters(model, trainable_prefixes=("fc.",), freeze_backbone=freeze_backbone)
        return model

    if model_name == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        _configure_trainable_parameters(
            model,
            trainable_prefixes=("classifier.",),
            freeze_backbone=freeze_backbone,
        )
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")


def create_optimizer(
    model: nn.Module,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Adam:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return Adam(parameters, lr=learning_rate, weight_decay=weight_decay)


def create_scheduler(
    optimizer: Adam,
    patience: int = 2,
    factor: float = 0.5,
) -> ReduceLROnPlateau:
    return ReduceLROnPlateau(optimizer, mode="min", patience=patience, factor=factor)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Adam | None = None,
    progress_label: str = "epoch",
) -> dict[str, object]:
    is_training = optimizer is not None
    model.train(mode=is_training)

    running_loss = 0.0
    running_correct = 0
    running_total = 0
    all_probabilities: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []
    all_paths: list[str] = []

    iterator = tqdm(loader, desc=progress_label, leave=False)
    for images, labels, paths in iterator:
        images = images.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            logits = model(images)
            loss = criterion(logits, labels)
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        running_correct += (predictions == labels).sum().item()
        running_total += batch_size

        all_probabilities.append(probabilities.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        all_predictions.append(predictions.detach().cpu().numpy())
        all_paths.extend(paths)

        iterator.set_postfix(
            loss=running_loss / max(running_total, 1),
            acc=running_correct / max(running_total, 1),
        )

    probabilities_array = np.concatenate(all_probabilities, axis=0)
    labels_array = np.concatenate(all_labels, axis=0)
    predictions_array = np.concatenate(all_predictions, axis=0)

    return {
        "loss": running_loss / max(running_total, 1),
        "accuracy": running_correct / max(running_total, 1),
        "probabilities": probabilities_array,
        "labels": labels_array,
        "predictions": predictions_array,
        "paths": all_paths,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Adam,
    scheduler: ReduceLROnPlateau | None,
    device: torch.device,
    num_epochs: int = 10,
) -> tuple[nn.Module, TrainingArtifacts]:
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "learning_rate": [],
    }

    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    best_val_accuracy = float("-inf")

    for epoch in range(1, num_epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device=device,
            optimizer=optimizer,
            progress_label=f"train {epoch}/{num_epochs}",
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device=device,
            optimizer=None,
            progress_label=f"val {epoch}/{num_epochs}",
        )

        if scheduler is not None:
            scheduler.step(val_metrics["loss"])

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(float(train_metrics["loss"]))
        history["val_loss"].append(float(val_metrics["loss"]))
        history["train_accuracy"].append(float(train_metrics["accuracy"]))
        history["val_accuracy"].append(float(val_metrics["accuracy"]))
        history["learning_rate"].append(float(current_lr))

        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = float(val_metrics["accuracy"])
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    artifacts = TrainingArtifacts(
        history=history,
        best_epoch=best_epoch,
        best_val_accuracy=best_val_accuracy,
    )
    return model, artifacts


def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    class_names: Iterable[str],
    device: torch.device,
) -> pd.DataFrame:
    class_names = list(class_names)
    criterion = nn.CrossEntropyLoss()
    metrics = run_epoch(
        model,
        loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        progress_label="predict",
    )

    probabilities = metrics["probabilities"]
    labels = metrics["labels"]
    predictions = metrics["predictions"]
    paths = metrics["paths"]

    data = {
        "path": paths,
        "true_idx": labels,
        "pred_idx": predictions,
        "true_label": [class_names[index] for index in labels],
        "pred_label": [class_names[index] for index in predictions],
        "is_correct": labels == predictions,
    }
    for index, class_name in enumerate(class_names):
        data[f"prob_{class_name}"] = probabilities[:, index]

    return pd.DataFrame(data)


def predict_inference_loader(
    model: nn.Module,
    loader: DataLoader,
    class_names: Iterable[str],
    device: torch.device,
) -> pd.DataFrame:
    class_names = list(class_names)
    model.eval()
    rows: list[dict[str, object]] = []

    iterator = tqdm(loader, desc="inference", leave=False)
    with torch.no_grad():
        for images, paths in iterator:
            images = images.to(device)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            predictions = probabilities.argmax(axis=1)

            for path, pred_idx, probs in zip(paths, predictions, probabilities):
                row = {
                    "path": path,
                    "pred_idx": int(pred_idx),
                    "pred_label": class_names[int(pred_idx)],
                }
                for index, class_name in enumerate(class_names):
                    row[f"prob_{class_name}"] = float(probs[index])
                rows.append(row)

    return pd.DataFrame(rows)


def plot_training_history(
    history: dict[str, list[float]],
    save_path: Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss vs Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_accuracy"], label="train")
    axes[1].plot(epochs, history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy vs Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, axes


def plot_roc_curve(
    prediction_df: pd.DataFrame,
    positive_label: str = "cat",
    save_path: Path | None = None,
) -> tuple[plt.Figure, plt.Axes, dict[str, float]]:
    y_true = (prediction_df["true_label"] == positive_label).astype(int)
    y_score = prediction_df[f"prob_{positive_label}"].to_numpy()
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title(f"ROC Curve ({positive_label})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    summary = {
        "auc": float(roc_auc),
        "fpr_points": int(len(fpr)),
        "threshold_count": int(len(thresholds)),
    }
    return fig, ax, summary


def plot_precision_recall_curve(
    prediction_df: pd.DataFrame,
    positive_label: str = "cat",
    save_path: Path | None = None,
) -> tuple[plt.Figure, plt.Axes, dict[str, float]]:
    y_true = (prediction_df["true_label"] == positive_label).astype(int)
    y_score = prediction_df[f"prob_{positive_label}"].to_numpy()
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    average_precision = average_precision_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label=f"AP = {average_precision:.4f}")
    ax.set_title(f"Precision-Recall Curve ({positive_label})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    summary = {
        "average_precision": float(average_precision),
        "recall_points": int(len(recall)),
        "threshold_count": int(len(thresholds)),
    }
    return fig, ax, summary


def plot_confusion_matrix(
    prediction_df: pd.DataFrame,
    class_names: Iterable[str],
    save_path: Path | None = None,
) -> tuple[plt.Figure, plt.Axes, np.ndarray]:
    class_names = list(class_names)
    matrix = confusion_matrix(
        prediction_df["true_label"],
        prediction_df["pred_label"],
        labels=class_names,
    )

    fig, ax = plt.subplots(figsize=(5, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(class_names)), labels=class_names)
    ax.set_yticks(np.arange(len(class_names)), labels=class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, int(matrix[row, col]), ha="center", va="center")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, ax, matrix


def show_prediction_grid(
    prediction_df: pd.DataFrame,
    nrows: int = 5,
    ncols: int = 5,
    sample_mode: str = "head",
    save_path: Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    total = nrows * ncols
    if sample_mode == "random":
        display_df = prediction_df.sample(min(total, len(prediction_df)), random_state=42)
    else:
        display_df = prediction_df.head(total)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes_array = np.atleast_2d(axes)

    for ax in axes_array.flat:
        ax.axis("off")

    for ax, (_, row) in zip(axes_array.flat, display_df.iterrows()):
        image = Image.open(row["path"]).convert("RGB")
        true_label = row["true_label"] if "true_label" in row.index and pd.notna(row["true_label"]) else "unknown"
        ax.imshow(image)
        ax.set_title(f"label: {true_label}, pred: {row['pred_label']}", fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, axes_array


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    class_names: Iterable[str],
    image_size: tuple[int, int],
    model_name: str,
    pretrained: bool,
    freeze_backbone: bool,
    history: dict[str, list[float]],
    extra_metadata: dict[str, object] | None = None,
) -> Path:
    payload = {
        "model_name": model_name,
        "state_dict": model.state_dict(),
        "class_names": list(class_names),
        "image_size": list(image_size),
        "pretrained": pretrained,
        "freeze_backbone": freeze_backbone,
        "normalization": {
            "mean": list(get_normalization_stats(pretrained)[0]),
            "std": list(get_normalization_stats(pretrained)[1]),
        },
        "history": history,
    }
    if extra_metadata:
        payload["extra_metadata"] = extra_metadata

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: Path,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, object]]:
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    model = get_model(
        model_name=str(payload["model_name"]),
        num_classes=len(payload["class_names"]),
        pretrained=False,
        freeze_backbone=False,
    )
    model.load_state_dict(payload["state_dict"])
    return model, payload


def predict_folder(
    folder_path: Path,
    checkpoint_path: Path,
    batch_size: int = 32,
    num_workers: int = 0,
    device: torch.device | None = None,
) -> pd.DataFrame:
    model, payload = load_checkpoint(checkpoint_path, map_location="cpu")
    class_names = payload["class_names"]
    image_size = tuple(payload["image_size"])
    pretrained = bool(payload["pretrained"])

    device = device or get_device()
    model = model.to(device)

    loader, _ = build_inference_loader(
        folder_path=folder_path,
        image_size=image_size,
        pretrained=pretrained,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    return predict_inference_loader(
        model=model,
        loader=loader,
        class_names=class_names,
        device=device,
    )


def save_history_json(history: dict[str, list[float]], history_path: Path) -> Path:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return history_path
