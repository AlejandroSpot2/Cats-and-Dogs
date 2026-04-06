from __future__ import annotations

import json
from pathlib import Path


def to_source_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def md(source: str) -> dict[str, object]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": to_source_lines(source.strip() + "\n"),
    }


def code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_source_lines(source.strip() + "\n"),
    }


def notebook(cells: list[dict[str, object]]) -> dict[str, object]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def embedded_package_bootstrap_code(project_root: Path) -> str:
    package_dir = project_root / "src" / "cats_dogs_hw"
    package_files: dict[str, str] = {}
    for path in sorted(package_dir.glob("*.py")):
        relative = f"cats_dogs_hw/{path.name}"
        package_files[relative] = path.read_text(encoding="utf-8")

    lines = [
        "from __future__ import annotations",
        "",
        "import sys",
        "from pathlib import Path",
        "",
        "def guess_project_root() -> Path:",
        "    cwd = Path.cwd().resolve()",
        "    candidates = [cwd, cwd.parent]",
        "    for candidate in candidates:",
        "        if (candidate / 'src' / 'cats_dogs_hw').exists():",
        "            return candidate",
        "        if (candidate / 'kagglecatsanddogs_5340').exists():",
        "            return candidate",
        "    return cwd",
        "",
        "PROJECT_ROOT = guess_project_root()",
        "SRC_ROOT = PROJECT_ROOT / 'src'",
        "PACKAGE_ROOT = SRC_ROOT / 'cats_dogs_hw'",
        "EMBEDDED_PACKAGE_FILES = {",
    ]

    for relative, contents in package_files.items():
        lines.append(f"    {relative!r}: {contents!r},")
    lines.extend(
        [
            "}",
            "",
            "if not PACKAGE_ROOT.exists():",
            "    for relative_path, contents in EMBEDDED_PACKAGE_FILES.items():",
            "        target = SRC_ROOT / relative_path",
            "        target.parent.mkdir(parents=True, exist_ok=True)",
            "        target.write_text(contents, encoding='utf-8')",
            "",
            "if str(SRC_ROOT) not in sys.path:",
            "    sys.path.insert(0, str(SRC_ROOT))",
            "",
            "print(f'PROJECT_ROOT = {PROJECT_ROOT}')",
            "print(f'SRC_ROOT = {SRC_ROOT}')",
        ]
    )
    return "\n".join(lines)


def dependency_setup_code() -> str:
    return """
from __future__ import annotations

import importlib.util
import subprocess
import sys

IN_COLAB = importlib.util.find_spec("google.colab") is not None

REQUIRED_PACKAGES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "sklearn": "scikit-learn",
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "PIL": "pillow",
    "tqdm": "tqdm",
}

missing = [
    pip_name
    for module_name, pip_name in REQUIRED_PACKAGES.items()
    if importlib.util.find_spec(module_name) is None
]

if missing:
    print("Installing missing packages:", ", ".join(missing))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *missing])
else:
    print("All required packages are already installed.")

print(f"Running in Colab: {IN_COLAB}")
print(f"Python executable: {sys.executable}")
""".strip()


def train_notebook_cells(project_root: Path) -> list[dict[str, object]]:
    return [
        md(
            """
# PHYS303 HW04: Cats vs Dogs

Reusable training/evaluation notebook for the April 2 deliverable.

This notebook is designed to work in two modes:
- locally inside this repo
- in Google Colab, even if the `src/` package is not present yet

Main outputs:
- `manifests/clean_manifest.csv`
- `manifests/split_manifest.csv`
- `outputs/checkpoints/best_model.pt`
- `outputs/figures/loss_accuracy.png`
- `outputs/figures/roc_curve_cat.png`
- `outputs/figures/pr_curve_cat.png`
"""
        ),
        code(dependency_setup_code()),
        code(embedded_package_bootstrap_code(project_root)),
        code(
            """
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from cats_dogs_hw import (
    NotebookConfig,
    build_clean_manifest,
    build_dataloaders,
    build_project_paths,
    collect_predictions,
    create_optimizer,
    create_scheduler,
    ensure_project_dirs,
    get_device,
    get_model,
    guess_raw_data_root,
    load_checkpoint,
    plot_confusion_matrix,
    plot_precision_recall_curve,
    plot_roc_curve,
    plot_training_history,
    save_checkpoint,
    save_history_json,
    set_seed,
    show_prediction_grid,
    stratified_train_val_split,
    summarize_manifest,
)
"""
        ),
        md("### Hyperparameters"),
        code(
            """
DATASET_ROOT_OVERRIDE = None
REBUILD_MANIFESTS = False
REBUILD_SPLIT = False
SMOKE_TEST = False

cfg = replace(
    NotebookConfig(),
    model_name="resnet18",
    pretrained=True,
    freeze_backbone=True,
    batch_size=32,
    num_workers=0,
    num_epochs=5,
    learning_rate=1e-3,
)

MAX_TRAIN_SAMPLES = 256 if SMOKE_TEST else None
MAX_VAL_SAMPLES = 128 if SMOKE_TEST else None
cfg
"""
        ),
        md("### Project paths and environment"),
        code(
            """
raw_data_root = (
    Path(DATASET_ROOT_OVERRIDE).expanduser().resolve()
    if DATASET_ROOT_OVERRIDE
    else guess_raw_data_root(PROJECT_ROOT)
)

paths = build_project_paths(PROJECT_ROOT, raw_data_root=raw_data_root)
device = get_device()

set_seed(cfg.seed)
ensure_project_dirs(paths)

print(f"Torch version: {torch.__version__}")
print(f"Device: {device}")
print(f"Raw data root: {paths.raw_data_root}")
print(f"Clean data root: {paths.clean_data_root}")
"""
        ),
        md(
            """
### Data preprocessing

The assignment explicitly asks for:
- removal of corrupted images
- filtering 0-byte files
- explicit handling of the known bad `Cat/666.jpg`
- forcing all kept images to 3-channel RGB

The clean manifest is cached on disk, so rerunning the notebook does not need to recopy the dataset unless you ask for a rebuild.
"""
        ),
        code(
            """
clean_manifest = build_clean_manifest(
    raw_data_root=paths.raw_data_root,
    clean_data_root=paths.clean_data_root,
    manifest_path=paths.clean_manifest_path,
    reuse_existing=not REBUILD_MANIFESTS,
)

clean_manifest.head()
"""
        ),
        code(
            """
summary = summarize_manifest(clean_manifest)
invalid_examples = clean_manifest.loc[clean_manifest["status"] != "ok"].head(10)

display(summary.to_frame())
display(invalid_examples)
"""
        ),
        md("### Train / validation split"),
        code(
            """
split_manifest = stratified_train_val_split(
    clean_manifest,
    val_fraction=cfg.val_fraction,
    seed=cfg.seed,
    split_path=paths.split_manifest_path,
    reuse_existing=not REBUILD_SPLIT,
)

split_manifest.groupby(["split", "label"]).size()
"""
        ),
        md("### Visual sanity check"),
        code(
            """
sample_rows = (
    split_manifest.loc[split_manifest["status"] == "ok"]
    .groupby(["split", "label"], group_keys=False)
    .head(2)
)

fig, axes = plt.subplots(2, 2, figsize=(8, 8))
for ax, (_, row) in zip(axes.flat, sample_rows.iterrows()):
    image = plt.imread(row["clean_path"])
    ax.imshow(image)
    ax.set_title(f"{row['split']} | {row['label']}")
    ax.axis("off")

plt.tight_layout()
"""
        ),
        md("### Dataloaders"),
        code(
            """
train_loader, val_loader = build_dataloaders(
    split_manifest=split_manifest,
    class_names=cfg.class_names,
    image_size=cfg.image_size,
    batch_size=cfg.batch_size,
    num_workers=cfg.num_workers,
    pretrained=cfg.pretrained,
    max_train_samples=MAX_TRAIN_SAMPLES,
    max_val_samples=MAX_VAL_SAMPLES,
)

len(train_loader.dataset), len(val_loader.dataset)
"""
        ),
        code(
            """
images, labels, image_paths = next(iter(train_loader))
print("batch image tensor shape:", tuple(images.shape))
print("batch labels shape:", tuple(labels.shape))
print("first file names:", [Path(path).name for path in image_paths[:5]])
"""
        ),
        md("### Model, loss, optimizer, scheduler"),
        code(
            """
model = get_model(
    model_name=cfg.model_name,
    num_classes=len(cfg.class_names),
    pretrained=cfg.pretrained,
    freeze_backbone=cfg.freeze_backbone,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = create_optimizer(
    model,
    learning_rate=cfg.learning_rate,
    weight_decay=cfg.weight_decay,
)
scheduler = create_scheduler(
    optimizer,
    patience=cfg.scheduler_patience,
    factor=cfg.scheduler_factor,
)

trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
total_params = sum(parameter.numel() for parameter in model.parameters())

print(f"trainable params: {trainable_params:,}")
print(f"total params: {total_params:,}")
"""
        ),
        md(
            """
### Training and validation

This is the main training cell. For quick debugging, set `SMOKE_TEST = True` or reduce `cfg.num_epochs`.
"""
        ),
        code(
            """
model, artifacts = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    scheduler=scheduler,
    device=device,
    num_epochs=cfg.num_epochs,
)

artifacts
"""
        ),
        md("### Validation predictions"),
        code(
            """
val_predictions = collect_predictions(
    model=model,
    loader=val_loader,
    class_names=cfg.class_names,
    device=device,
)

val_predictions.head()
"""
        ),
        md("### Loss and accuracy figures"),
        code(
            """
loss_accuracy_path = paths.figures_dir / "loss_accuracy.png"
fig_history, _ = plot_training_history(artifacts.history, save_path=loss_accuracy_path)
print(loss_accuracy_path)
"""
        ),
        md("### ROC and Precision-Recall"),
        code(
            """
roc_path = paths.figures_dir / "roc_curve_cat.png"
pr_path = paths.figures_dir / "pr_curve_cat.png"

fig_roc, _, roc_summary = plot_roc_curve(
    val_predictions,
    positive_label="cat",
    save_path=roc_path,
)
fig_pr, _, pr_summary = plot_precision_recall_curve(
    val_predictions,
    positive_label="cat",
    save_path=pr_path,
)

print("ROC summary:", roc_summary)
print("PR summary:", pr_summary)
"""
        ),
        md("### Confusion matrix and qualitative predictions"),
        code(
            """
confusion_path = paths.figures_dir / "confusion_matrix.png"
grid_path = paths.figures_dir / "prediction_grid.png"

fig_cm, _, cm = plot_confusion_matrix(
    val_predictions,
    class_names=cfg.class_names,
    save_path=confusion_path,
)

incorrect_predictions = val_predictions.loc[~val_predictions["is_correct"]]
grid_source = incorrect_predictions if not incorrect_predictions.empty else val_predictions
fig_grid, _ = show_prediction_grid(
    grid_source,
    nrows=5,
    ncols=5,
    sample_mode="head",
    save_path=grid_path,
)

print("Confusion matrix:")
print(cm)
print(confusion_path)
print(grid_path)
"""
        ),
        md("### Save checkpoint and metadata"),
        code(
            """
checkpoint_path = save_checkpoint(
    checkpoint_path=paths.best_checkpoint_path,
    model=model,
    class_names=cfg.class_names,
    image_size=cfg.image_size,
    model_name=cfg.model_name,
    pretrained=cfg.pretrained,
    freeze_backbone=cfg.freeze_backbone,
    history=artifacts.history,
    extra_metadata={
        "best_epoch": artifacts.best_epoch,
        "best_val_accuracy": artifacts.best_val_accuracy,
        "project_root": str(PROJECT_ROOT),
        "raw_data_root": str(paths.raw_data_root),
    },
)

history_path = save_history_json(artifacts.history, paths.history_path)
val_predictions_path = paths.logs_dir / "val_predictions.csv"
val_predictions.to_csv(val_predictions_path, index=False)

run_metadata_path = paths.logs_dir / "run_metadata.json"
run_metadata = {
    "config": cfg.as_dict(),
    "best_epoch": artifacts.best_epoch,
    "best_val_accuracy": artifacts.best_val_accuracy,
    "smoke_test": SMOKE_TEST,
}
run_metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

print(checkpoint_path)
print(history_path)
print(val_predictions_path)
print(run_metadata_path)
"""
        ),
        md("### Reload smoke test"),
        code(
            """
reloaded_model, checkpoint_payload = load_checkpoint(paths.best_checkpoint_path, map_location=device)
reloaded_model = reloaded_model.to(device)
reloaded_model.eval()

sample_images, sample_labels, sample_paths = next(iter(val_loader))
with torch.no_grad():
    sample_logits = reloaded_model(sample_images.to(device))
    sample_probs = torch.softmax(sample_logits, dim=1).cpu()
    sample_preds = sample_probs.argmax(dim=1)

list(
    zip(
        [Path(path).name for path in sample_paths[:5]],
        sample_labels[:5].tolist(),
        sample_preds[:5].tolist(),
    )
)
"""
        ),
        md(
            """
### Bridge to the April 7 challenge

The challenge notebook reuses the saved checkpoint and the same preprocessing path.

Expected pattern:

```python
challenge_predictions = predict_folder(
    folder_path=Path("/path/to/challenge_images"),
    checkpoint_path=paths.best_checkpoint_path,
    batch_size=32,
)
```
"""
        ),
    ]


def challenge_notebook_cells(project_root: Path) -> list[dict[str, object]]:
    return [
        md(
            """
# PHYS303 HW04: Cats vs Dogs Challenge

Thin inference notebook for the April 7 in-class challenge.

This notebook assumes you already trained and saved a checkpoint from `01_hw04_train_eval.ipynb`.
"""
        ),
        code(dependency_setup_code()),
        code(embedded_package_bootstrap_code(project_root)),
        code(
            """
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from cats_dogs_hw import (
    NotebookConfig,
    build_project_paths,
    plot_precision_recall_curve,
    plot_roc_curve,
    predict_folder,
    show_prediction_grid,
)
"""
        ),
        md("### Paths"),
        code(
            """
CHECKPOINT_PATH_OVERRIDE = None
CHALLENGE_DIR_OVERRIDE = None
LABELS_CSV_OVERRIDE = None

cfg = replace(NotebookConfig(), model_name="resnet18", pretrained=True)
paths = build_project_paths(PROJECT_ROOT)

checkpoint_path = (
    Path(CHECKPOINT_PATH_OVERRIDE).expanduser().resolve()
    if CHECKPOINT_PATH_OVERRIDE
    else paths.best_checkpoint_path
)
challenge_dir = (
    Path(CHALLENGE_DIR_OVERRIDE).expanduser().resolve()
    if CHALLENGE_DIR_OVERRIDE
    else PROJECT_ROOT / "challenge_images"
)

print(f"Checkpoint path: {checkpoint_path}")
print(f"Challenge folder: {challenge_dir}")
"""
        ),
        md("### Run predictions"),
        code(
            """
challenge_predictions = predict_folder(
    folder_path=challenge_dir,
    checkpoint_path=checkpoint_path,
    batch_size=cfg.batch_size,
    num_workers=cfg.num_workers,
)

challenge_predictions.head()
"""
        ),
        md(
            """
### Optional labels

If you have labels in a CSV, point `LABELS_CSV_OVERRIDE` to a file with at least:
- `path` or `file_name`
- `true_label`

If your challenge images are already inside `Cat/` and `Dog/` folders, the helper below can infer labels from the parent folder name.
"""
        ),
        code(
            """
def attach_optional_labels(prediction_df: pd.DataFrame, labels_csv_path: str | None = None) -> pd.DataFrame:
    result = prediction_df.copy()
    result["file_name"] = result["path"].map(lambda value: Path(value).name)

    inferred_parent_labels = result["path"].map(lambda value: Path(value).parent.name.casefold())
    valid_inferred = inferred_parent_labels.where(inferred_parent_labels.isin(["cat", "dog"]))
    result["true_label"] = valid_inferred

    if labels_csv_path:
        labels_df = pd.read_csv(labels_csv_path)
        if "path" in labels_df.columns:
            labels_df["file_name"] = labels_df["path"].map(lambda value: Path(value).name)
        merged = result.drop(columns=["true_label"]).merge(
            labels_df[["file_name", "true_label"]],
            on="file_name",
            how="left",
        )
        return merged

    return result


challenge_predictions_labeled = attach_optional_labels(
    challenge_predictions,
    labels_csv_path=LABELS_CSV_OVERRIDE,
)
challenge_predictions_labeled.head()
"""
        ),
        md("### ROC and PR for cats"),
        code(
            """
if challenge_predictions_labeled["true_label"].notna().all():
    challenge_roc_path = paths.figures_dir / "challenge_roc_curve_cat.png"
    challenge_pr_path = paths.figures_dir / "challenge_pr_curve_cat.png"

    _, _, roc_summary = plot_roc_curve(
        challenge_predictions_labeled,
        positive_label="cat",
        save_path=challenge_roc_path,
    )
    _, _, pr_summary = plot_precision_recall_curve(
        challenge_predictions_labeled,
        positive_label="cat",
        save_path=challenge_pr_path,
    )

    print("ROC summary:", roc_summary)
    print("PR summary:", pr_summary)
    print(challenge_roc_path)
    print(challenge_pr_path)
else:
    print("ROC/PR skipped because true labels are missing for at least one image.")
"""
        ),
        md("### 5x5 image panel"),
        code(
            """
challenge_grid_path = paths.figures_dir / "challenge_prediction_grid.png"
show_prediction_grid(
    challenge_predictions_labeled,
    nrows=5,
    ncols=5,
    sample_mode="head",
    save_path=challenge_grid_path,
)
print(challenge_grid_path)
"""
        ),
        md("### Save challenge predictions"),
        code(
            """
challenge_predictions_path = paths.logs_dir / "challenge_predictions.csv"
challenge_predictions_labeled.to_csv(challenge_predictions_path, index=False)
print(challenge_predictions_path)
"""
        ),
        md(
            """
### Submission checklist

- notebook/code used in class
- ROC curve for cats
- 5x5 image panel
- saved predictions CSV
"""
        ),
    ]


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    notebooks_dir = project_root / "notebooks"
    notebooks_dir.mkdir(parents=True, exist_ok=True)

    targets = {
        notebooks_dir / "01_hw04_train_eval.ipynb": notebook(train_notebook_cells(project_root)),
        notebooks_dir / "02_hw04_challenge.ipynb": notebook(challenge_notebook_cells(project_root)),
    }

    for path, payload in targets.items():
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
