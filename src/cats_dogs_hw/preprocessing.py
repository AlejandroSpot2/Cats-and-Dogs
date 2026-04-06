from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from .config import DEFAULT_CLASS_NAMES, ProjectPaths


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
KNOWN_BAD_RELATIVE_PATHS = {"cat/666.jpg"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_project_dirs(paths: ProjectPaths) -> list[Path]:
    created = []
    for directory in (
        paths.clean_data_root,
        paths.manifests_dir,
        paths.outputs_dir,
        paths.checkpoints_dir,
        paths.figures_dir,
        paths.logs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
        created.append(directory)
    return created


def _extract_relative_petimages_path(path_value: str | Path | None) -> str:
    if path_value is None:
        return ""
    if isinstance(path_value, float) and pd.isna(path_value):
        return ""
    path = Path(path_value)
    parts_lower = [part.casefold() for part in path.parts]
    if "petimages" in parts_lower:
        index = parts_lower.index("petimages")
        return str(Path(*path.parts[index + 1 :]))
    if len(path.parts) >= 2:
        return str(Path(*path.parts[-2:]))
    return str(path)


def _normalize_loaded_manifest(
    manifest: pd.DataFrame,
    raw_data_root: Path,
    clean_data_root: Path,
) -> pd.DataFrame:
    normalized = manifest.copy()

    if "relative_path" not in normalized.columns:
        relative_from_source = normalized.get("source_path", pd.Series([""] * len(normalized))).map(
            _extract_relative_petimages_path
        )
        relative_from_clean = normalized.get("clean_path", pd.Series([""] * len(normalized))).map(
            _extract_relative_petimages_path
        )
        normalized["relative_path"] = relative_from_source.where(relative_from_source != "", relative_from_clean)

    normalized["relative_path"] = normalized["relative_path"].fillna("").astype(str)
    normalized["source_path"] = normalized["relative_path"].map(
        lambda rel: str(raw_data_root / rel) if rel else ""
    )
    normalized["clean_path"] = normalized.apply(
        lambda row: str(clean_data_root / row["relative_path"])
        if row["relative_path"] and row.get("status", "invalid") == "ok"
        else "",
        axis=1,
    )
    return normalized


def guess_raw_data_root(project_root: Path | None = None) -> Path:
    root = (project_root or Path.cwd()).resolve()
    candidates = [
        root / "kagglecatsanddogs_5340" / "PetImages",
        root / "PetImages",
        root.parent / "kagglecatsanddogs_5340" / "PetImages",
        Path("/content/kagglecatsanddogs_5340/PetImages"),
        Path("/content/PetImages"),
        Path("/content/drive/MyDrive/kagglecatsanddogs_5340/PetImages"),
        Path("/content/drive/MyDrive/PetImages"),
    ]

    for candidate in candidates:
        if (candidate / "Cat").exists() and (candidate / "Dog").exists():
            return candidate

    raise FileNotFoundError(
        "Could not find the PetImages dataset. Expected a folder containing both 'Cat' and 'Dog'."
    )


def discover_image_paths(
    raw_data_root: Path,
    class_names: Iterable[str] = DEFAULT_CLASS_NAMES,
) -> list[Path]:
    normalized = {class_name.casefold() for class_name in class_names}
    if not raw_data_root.exists():
        raise FileNotFoundError(f"Raw data root does not exist: {raw_data_root}")

    image_paths: list[Path] = []
    for path in sorted(raw_data_root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.casefold() not in IMAGE_EXTENSIONS:
            continue
        if path.parent.name.casefold() not in normalized:
            continue
        image_paths.append(path)
    return image_paths


def infer_binary_label(image_path: Path) -> str:
    label = image_path.parent.name.casefold()
    if label not in DEFAULT_CLASS_NAMES:
        raise ValueError(f"Unsupported label folder: {image_path.parent.name}")
    return label


def inspect_image(image_path: Path) -> dict[str, object]:
    file_size_bytes = image_path.stat().st_size
    relative_key = "/".join(image_path.parts[-2:]).casefold()
    record: dict[str, object] = {
        "source_path": str(image_path),
        "label": infer_binary_label(image_path),
        "file_name": image_path.name,
        "file_size_bytes": file_size_bytes,
        "status": "invalid",
        "rejection_reason": "",
        "mode_original": "",
        "mode_final": "",
        "channel_count_original": 0,
        "width": 0,
        "height": 0,
    }

    if relative_key in KNOWN_BAD_RELATIVE_PATHS:
        record["rejection_reason"] = "known_bad_file_666"
        return record

    if file_size_bytes == 0:
        record["rejection_reason"] = "zero_byte_file"
        return record

    try:
        with Image.open(image_path) as image:
            record["mode_original"] = image.mode
            record["channel_count_original"] = len(image.getbands())
            record["width"], record["height"] = image.size
            record["mode_final"] = "RGB"
            record["status"] = "ok"
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        record["rejection_reason"] = exc.__class__.__name__

    return record


def destination_for_clean_copy(
    source_path: Path,
    raw_data_root: Path,
    clean_data_root: Path,
) -> Path:
    relative_path = source_path.relative_to(raw_data_root)
    return clean_data_root / relative_path


def save_clean_rgb_copy(
    source_path: Path,
    destination_path: Path,
) -> Path:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as image:
        rgb_image = image.convert("RGB")
        rgb_image.save(destination_path)
    return destination_path


def build_clean_manifest(
    raw_data_root: Path,
    clean_data_root: Path,
    manifest_path: Path | None = None,
    reuse_existing: bool = True,
) -> pd.DataFrame:
    if reuse_existing and manifest_path is not None and manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        normalized = _normalize_loaded_manifest(
            manifest=manifest,
            raw_data_root=raw_data_root,
            clean_data_root=clean_data_root,
        )
        normalized.to_csv(manifest_path, index=False)
        return normalized

    records: list[dict[str, object]] = []

    for source_path in discover_image_paths(raw_data_root):
        record = inspect_image(source_path)
        if record["status"] == "ok":
            destination_path = destination_for_clean_copy(
                source_path=source_path,
                raw_data_root=raw_data_root,
                clean_data_root=clean_data_root,
            )
            if not destination_path.exists():
                save_clean_rgb_copy(source_path, destination_path)
            record["clean_path"] = str(destination_path)
        else:
            record["clean_path"] = ""
        record["relative_path"] = str(source_path.relative_to(raw_data_root))

        records.append(record)

    manifest = pd.DataFrame.from_records(records)
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(manifest_path, index=False)
    return manifest


def summarize_manifest(manifest: pd.DataFrame) -> pd.Series:
    valid_mask = manifest["status"] == "ok"
    summary = {
        "total_files": int(len(manifest)),
        "valid_files": int(valid_mask.sum()),
        "invalid_files": int((~valid_mask).sum()),
        "converted_to_rgb": int(
            (valid_mask & (manifest["mode_original"].fillna("") != "RGB")).sum()
        ),
        "cat_files": int((valid_mask & (manifest["label"] == "cat")).sum()),
        "dog_files": int((valid_mask & (manifest["label"] == "dog")).sum()),
    }
    return pd.Series(summary, name="value")


def stratified_train_val_split(
    manifest: pd.DataFrame,
    val_fraction: float = 0.2,
    seed: int = 42,
    split_path: Path | None = None,
    reuse_existing: bool = True,
) -> pd.DataFrame:
    if reuse_existing and split_path is not None and split_path.exists():
        split_manifest = pd.read_csv(split_path)
        for column in ["source_path", "clean_path", "relative_path", "label", "status"]:
            if column in manifest.columns:
                split_manifest[column] = manifest[column]
        split_manifest.to_csv(split_path, index=False)
        return split_manifest

    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")

    split_manifest = manifest.copy()
    split_manifest["split"] = "excluded"
    valid_mask = split_manifest["status"] == "ok"
    rng = np.random.default_rng(seed)

    for label, group in split_manifest.loc[valid_mask].groupby("label", sort=True):
        indices = group.index.to_numpy()
        shuffled = rng.permutation(indices)
        if len(shuffled) < 2:
            split_manifest.loc[shuffled, "split"] = "train"
            continue

        val_count = int(round(len(shuffled) * val_fraction))
        val_count = max(1, min(val_count, len(shuffled) - 1))

        val_indices = shuffled[:val_count]
        train_indices = shuffled[val_count:]

        split_manifest.loc[train_indices, "split"] = "train"
        split_manifest.loc[val_indices, "split"] = "val"

    if split_path is not None:
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_manifest.to_csv(split_path, index=False)
    return split_manifest
