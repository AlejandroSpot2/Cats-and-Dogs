from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


DEFAULT_CLASS_NAMES = ("cat", "dog")


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    raw_data_root: Path
    clean_data_root: Path
    manifests_dir: Path
    outputs_dir: Path
    checkpoints_dir: Path
    figures_dir: Path
    logs_dir: Path

    @property
    def clean_manifest_path(self) -> Path:
        return self.manifests_dir / "clean_manifest.csv"

    @property
    def split_manifest_path(self) -> Path:
        return self.manifests_dir / "split_manifest.csv"

    @property
    def best_checkpoint_path(self) -> Path:
        return self.checkpoints_dir / "best_model.pt"

    @property
    def history_path(self) -> Path:
        return self.logs_dir / "history.json"

    def as_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in asdict(self).items()}


@dataclass(frozen=True)
class NotebookConfig:
    seed: int = 42
    class_names: tuple[str, str] = DEFAULT_CLASS_NAMES
    image_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    num_workers: int = 0
    val_fraction: float = 0.2
    learning_rate: float = 1e-3
    num_epochs: int = 10
    model_name: str = "resnet18"
    pretrained: bool = True
    freeze_backbone: bool = True
    weight_decay: float = 1e-4
    scheduler_patience: int = 2
    scheduler_factor: float = 0.5
    framework: str = "pytorch"
    extra: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["class_names"] = list(self.class_names)
        return data


def build_project_paths(
    project_root: Path | None = None,
    raw_data_root: Path | None = None,
    clean_data_root: Path | None = None,
) -> ProjectPaths:
    root = (project_root or Path.cwd()).resolve()
    return ProjectPaths(
        project_root=root,
        raw_data_root=(raw_data_root or (root / "kagglecatsanddogs_5340" / "PetImages")).resolve(),
        clean_data_root=(clean_data_root or (root / "data" / "clean" / "PetImages")).resolve(),
        manifests_dir=root / "manifests",
        outputs_dir=root / "outputs",
        checkpoints_dir=root / "outputs" / "checkpoints",
        figures_dir=root / "outputs" / "figures",
        logs_dir=root / "outputs" / "logs",
    )
